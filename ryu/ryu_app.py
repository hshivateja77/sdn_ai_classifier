import types
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, CONFIG_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib import hub
from ryu.lib.packet import packet, ethernet, ipv4, tcp, udp, ether_types
import time
from collections import defaultdict

from feature_extractor import extract_features
from decision_engine import classify


class MultiLayerSDN(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super(MultiLayerSDN, self).__init__(*args, **kwargs)
        self.datapaths   = {}
        self.mac_to_port = {}
        self.monitor_thread = hub.spawn(self.monitor)

        # ─── Real-Timestamp Flow Feature Cache ───────────────────────────────
        # Keyed by (dpid, eth_src, eth_dst).
        # Stores every packet's real arrival timestamp so we can compute
        # genuine IAT statistics matching the ISCX dataset measurement.
        self.flow_cache = defaultdict(lambda: {
            "fwd_timestamps": [],
            "bwd_timestamps": [],
            "burst_start":    None,
            "last_ts":        None,
            "active_windows": [],
            "idle_windows":   [],
            "created_at":     time.time(),
        })

    # ─── Monitoring Loop ──────────────────────────────────────────────────────
    def monitor(self):
        CACHE_TTL = 60   # seconds — evict cache entries older than this
        while True:
            now = time.time()
            for dp in self.datapaths.values():
                self.request_stats(dp)

            # Periodic dead cache eviction
            dead_keys = [
                k for k, v in self.flow_cache.items()
                if (now - v.get("created_at", now)) > CACHE_TTL
            ]
            for k in dead_keys:
                del self.flow_cache[k]
            if dead_keys:
                pass  # silently evict stale cache entries

            hub.sleep(5)

    def request_stats(self, datapath):
        parser = datapath.ofproto_parser
        req = parser.OFPFlowStatsRequest(datapath)
        datapath.send_msg(req)

    # ─── Flow Rule Injection (with idle eviction + FlowRemoved notification) ──
    def add_flow(self, datapath, priority, match, actions,
                 buffer_id=None, idle_timeout=15, hard_timeout=30):
        ofproto = datapath.ofproto
        parser  = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        kwargs = dict(
            datapath=datapath,
            priority=priority,
            match=match,
            instructions=inst,
            idle_timeout=idle_timeout,
            hard_timeout=hard_timeout,
            # Forces the switch to send FlowRemoved when this rule expires
            flags=ofproto.OFPFF_SEND_FLOW_REM,
        )
        if buffer_id:
            kwargs["buffer_id"] = buffer_id
        datapath.send_msg(parser.OFPFlowMod(**kwargs))

    # ─── Switch Handshake ─────────────────────────────────────────────────────
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_handler(self, ev):
        datapath = ev.msg.datapath
        ofproto  = datapath.ofproto
        parser   = datapath.ofproto_parser

        self.datapaths[datapath.id] = datapath
        self.mac_to_port.setdefault(datapath.id, {})
        # Switch connected silently

        # Table-Miss: send unknown packets to controller
        match   = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                          ofproto.OFPCML_NO_BUFFER)]
        self.add_flow(datapath, 0, match, actions, idle_timeout=0, hard_timeout=0)

    # ─── PacketIn: L2 Learning + Real Timestamp Capture ──────────────────────
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in_handler(self, ev):
        msg      = ev.msg
        datapath = msg.datapath
        ofproto  = datapath.ofproto
        parser   = datapath.ofproto_parser
        in_port  = msg.match['in_port']
        dpid     = datapath.id

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocols(ethernet.ethernet)[0]

        if eth.ethertype == ether_types.ETH_TYPE_LLDP:
            return

        dst = eth.dst
        src = eth.src

        # ── L2 MAC Learning ──────────────────────────────────────────────────
        self.mac_to_port[dpid][src] = in_port
        out_port = (self.mac_to_port[dpid][dst]
                    if dst in self.mac_to_port[dpid]
                    else ofproto.OFPP_FLOOD)
        actions = [parser.OFPActionOutput(out_port)]

        # ── Record REAL Arrival Timestamp ─────────────────────────────────────
        now     = time.time()
        fwd_key = (dpid, src, dst)
        bwd_key = (dpid, dst, src)

        fwd_cache = self.flow_cache[fwd_key]
        fwd_cache["fwd_timestamps"].append(now)

        bwd_cache = self.flow_cache[bwd_key]
        bwd_cache["bwd_timestamps"].append(now)

        # ── Active/Idle Window Tracking ───────────────────────────────────────
        IDLE_THRESHOLD = 0.1   # 100ms gap = new idle window
        if fwd_cache["last_ts"] is not None:
            gap = now - fwd_cache["last_ts"]
            if gap > IDLE_THRESHOLD:
                fwd_cache["idle_windows"].append(gap)
                if fwd_cache["burst_start"] is not None:
                    active_dur = fwd_cache["last_ts"] - fwd_cache["burst_start"]
                    fwd_cache["active_windows"].append(active_dur)
                fwd_cache["burst_start"] = now
            elif fwd_cache["burst_start"] is None:
                fwd_cache["burst_start"] = now
        else:
            fwd_cache["burst_start"] = now
        fwd_cache["last_ts"] = now

        # ── Install Flow Rule once route is known ─────────────────────────────
        if out_port != ofproto.OFPP_FLOOD:
            match = parser.OFPMatch(in_port=in_port, eth_dst=dst, eth_src=src)
            if msg.buffer_id != ofproto.OFP_NO_BUFFER:
                self.add_flow(datapath, 1, match, actions, msg.buffer_id)
                return
            else:
                self.add_flow(datapath, 1, match, actions)

        data = msg.data if msg.buffer_id == ofproto.OFP_NO_BUFFER else None
        out  = parser.OFPPacketOut(datapath=datapath, buffer_id=msg.buffer_id,
                                   in_port=in_port, actions=actions, data=data)
        datapath.send_msg(out)

    # ─── FlowRemoved: Instantly Purge Cache When Flow Dies ───────────────────
    @set_ev_cls(ofp_event.EventOFPFlowRemoved, MAIN_DISPATCHER)
    def flow_removed_handler(self, ev):
        msg   = ev.msg
        dpid  = msg.datapath.id
        match = msg.match

        src = match.get('eth_src', None)
        dst = match.get('eth_dst', None)

        if src and dst:
            fwd_key = (dpid, src, dst)
            bwd_key = (dpid, dst, src)
            if fwd_key in self.flow_cache:
                del self.flow_cache[fwd_key]
            if bwd_key in self.flow_cache:
                del self.flow_cache[bwd_key]

    # ─── FlowStats Reply: Bidirectional Merge + Single Classification ─────────
    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def stats_reply(self, ev):
        dpid = ev.msg.datapath.id

        # ── Step 1: Group all switch flow entries by canonical bidirectional key
        # Canonical key = (dpid, smaller_mac, larger_mac)
        # Both (A→B) and (B→A) flow entries map to the SAME key so we
        # classify one combined connection instead of two half-connections.
        # This prevents the server response direction (large bursts) being
        # misclassified as FT/P2P while the request direction is BROWSING.
        bidir_map = {}

        for stat in ev.msg.body:
            if stat.packet_count == 0:
                continue
            if stat.priority == 0:
                continue

            # Background noise filter — skip multicast/broadcast/ARP/IPv6
            is_noise = False
            if 'eth_dst' in stat.match:
                eth_dst = stat.match['eth_dst']
                if (eth_dst.startswith('33:33:') or
                        eth_dst.startswith('01:00:5e:') or
                        eth_dst == 'ff:ff:ff:ff:ff:ff'):
                    is_noise = True
            if 'eth_type' in stat.match:
                if stat.match['eth_type'] in [0x86dd, 0x0806]:
                    is_noise = True
            if is_noise:
                continue

            src = stat.match.get('eth_src', None)
            dst = stat.match.get('eth_dst', None)
            if not src or not dst:
                continue

            # Canonical key: lexicographically smaller MAC always first
            canon_key = (dpid, min(src, dst), max(src, dst))

            if canon_key not in bidir_map:
                bidir_map[canon_key] = {
                    "packet_count":  0,
                    "byte_count":    0,
                    "duration_sec":  stat.duration_sec,
                    "duration_nsec": stat.duration_nsec,
                    "src": src,
                    "dst": dst,
                }

            # Accumulate BOTH directions into one combined entry
            bidir_map[canon_key]["packet_count"] += stat.packet_count
            bidir_map[canon_key]["byte_count"]   += stat.byte_count

            # Keep the longest duration (most informative direction)
            if stat.duration_sec > bidir_map[canon_key]["duration_sec"]:
                bidir_map[canon_key]["duration_sec"]  = stat.duration_sec
                bidir_map[canon_key]["duration_nsec"] = stat.duration_nsec

        # ── Step 2: Classify ONCE per bidirectional connection ────────────────
        MIN_PACKETS = 10    # skip immature flows (TCP handshake only)
        MIN_BYTES   = 1000  # skip keepalive connections (<1KB)

        for canon_key, combined in bidir_map.items():
            _, mac_a, mac_b = canon_key

            # Apply thresholds on combined fwd+bwd counts
            if combined["packet_count"] < MIN_PACKETS:
                continue
            if combined["byte_count"] < MIN_BYTES:
                continue

            src = combined["src"]
            dst = combined["dst"]

            # Build a synthetic stat object so extract_features works unchanged
            synthetic_stat = types.SimpleNamespace(
                packet_count  = combined["packet_count"],
                byte_count    = combined["byte_count"],
                duration_sec  = combined["duration_sec"],
                duration_nsec = combined["duration_nsec"],
            )

            # Merge timestamp caches from BOTH directions for genuine IAT stats
            fwd_cache = self.flow_cache.get((dpid, src, dst))
            bwd_cache = self.flow_cache.get((dpid, dst, src))

            features      = extract_features(synthetic_stat, fwd_cache, bwd_cache)
            label, action = classify(features)

            # One clean line per connection using ↔ to show it is bidirectional
            print(f"[{mac_a} ↔ {mac_b}] Traffic: {label} → {action}")
