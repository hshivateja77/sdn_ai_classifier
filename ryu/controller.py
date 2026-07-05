import os
import sys
import pickle
import pandas as pd
import time
import numpy as np
from collections import defaultdict

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, CONFIG_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ipv4, ether_types
from ryu.lib import hub

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from utils.feature_extractor import extract_features_from_flow


class SDNController(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super(SDNController, self).__init__(*args, **kwargs)

        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # LOAD MODELS (UNCHANGED)
        self.attack_model = pickle.load(open(os.path.join(BASE_DIR, "models/cicids_model.pkl"), "rb"))
        self.attack_scaler = pickle.load(open(os.path.join(BASE_DIR, "models/scaler.pkl"), "rb"))

        self.app_model = pickle.load(open(os.path.join(BASE_DIR, "models/iscx_model.pkl"), "rb"))
        self.app_scaler = pickle.load(open(os.path.join(BASE_DIR, "models/iscx_scaler.pkl"), "rb"))
        self.label_encoder = pickle.load(open(os.path.join(BASE_DIR, "models/label_encoder.pkl"), "rb"))

        self.mac_to_port = {}
        self.datapaths = {}
        
        self.seen_flows=set()

        # REAL-TIME DPI STORE
        self.dpi_data = defaultdict(lambda: {
                      "sizes": [],
                   "timestamps": []
                })

        self.monitor_thread = hub.spawn(self.monitor)

        self.logger.info(" REAL-TIME DPI (FIXED FEATURES) Controller Started")
        

    # ---------------- SWITCH ----------------
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):

        dp = ev.msg.datapath
        self.datapaths[dp.id] = dp

        parser = dp.ofproto_parser
        ofproto = dp.ofproto

        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER, ofproto.OFPCML_NO_BUFFER)]

        dp.send_msg(parser.OFPFlowMod(
            datapath=dp,
            priority=0,
            match=match,
            instructions=[parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        ))

        self.logger.info(f"Switch {dp.id} connected")

    # ---------------- PACKET IN (REAL DPI) ----------------
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):

        msg = ev.msg
        dp = msg.datapath
        ofp = dp.ofproto
        parser = dp.ofproto_parser

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)

        if eth is None or eth.ethertype == ether_types.ETH_TYPE_LLDP:
            return

        ip = pkt.get_protocol(ipv4.ipv4)

        # REAL-TIME DPI UPDATE
        if ip:
            src_ip = ip.src
            self.dpi_data[src_ip]["sizes"].append(len(msg.data))
            self.dpi_data[src_ip]["timestamps"].append(time.time())
            if len(self.dpi_data[src_ip]["sizes"]) > 50:
                self.dpi_data[src_ip]["sizes"].pop(0)
                self.dpi_data[src_ip]["timestamps"].pop(0)

        # NORMAL SWITCH
        dst = eth.dst
        src = eth.src
        dpid = dp.id

        self.mac_to_port.setdefault(dpid, {})
        in_port = msg.match['in_port']
        self.mac_to_port[dpid][src] = in_port

        out_port = self.mac_to_port[dpid].get(dst, ofp.OFPP_FLOOD)
        actions = [parser.OFPActionOutput(out_port)]

        if out_port != ofp.OFPP_FLOOD:
            dp.send_msg(parser.OFPFlowMod(
                datapath=dp,
                priority=1,
                match=parser.OFPMatch(in_port=in_port, eth_dst=dst),
                instructions=[parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
            ))

        dp.send_msg(parser.OFPPacketOut(
            datapath=dp,
            buffer_id=msg.buffer_id,
            in_port=in_port,
            actions=actions,
            data=msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        ))

    # ---------------- MONITOR ----------------
    def monitor(self):
        while True:
            for dp in list(self.datapaths.values()):
                dp.send_msg(dp.ofproto_parser.OFPFlowStatsRequest(dp))
            hub.sleep(10)

    # ---------------- ML ----------------
    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats_handler(self, ev):

        for stat in ev.msg.body:

            flow_id=str(stat.match)

            if flow_id in self.seen_flows:
                continue
            self.seen_flows.add(flow_id)

            if stat.packet_count < 2:
                continue

            data = extract_features_from_flow(stat)
            if data is None:
                continue

            try:
                # ATTACK DETECTION
                X1 = pd.DataFrame([data["attack"]], columns=[
                    "duration","packet_count","byte_count",
                    "packet_rate","byte_rate","avg_packet_size",
                    "protocol","src_port","dst_port"
                ]).fillna(0)

                attack = self.attack_model.predict(self.attack_scaler.transform(X1))[0]

                if attack != "BENIGN":
                    self.logger.info(f"ATTACK DETECTED → {attack}")
                    continue

                # FLOW FEATURES (MATCH TRAINING)
                flow = data["flow"]

                duration = flow[0]
                packet_count = flow[1]
                byte_count = flow[2]
                packet_rate = flow[3]
                byte_rate = flow[4]
                avg_packet_size = flow[5]
                flowpktspersecond=flow[3]
                flowbytespersecond=flow[4]
                
                mean_flowiat=0
                std_flowiat=0
                mean_active=duration

                # DPI ENHANCEMENT (SAFE)
                pkt_var=0
                iat_var=0
                burst_rate=0
                for ip,val in self.dpi_data.items():
                    sizes=val["sizes"]
                    times=val["timestamps"]
                    if len(sizes)>5:
                        pkt_var=np.var(sizes)
                    if len(times)>5:
                        iat=np.diff(times)
                        iat_var=np.var(iat)
                        mean_flowiat=np.mean(iat)
                        std_flowiat=np.std(iat)
                        iat_var=np.var(iat)

                        active_time=times[-1]-times[0]
                        if active_time>0:
                            burst_rate=len(times)/active_time
                    break
                
                features = [
                    duration,
                    flowpktspersecond,
                    flowbytespersecond,
                    mean_flowiat,
                    std_flowiat,
                    mean_active,
                    pkt_var,
                    iat_var,
                    burst_rate
                    ]

                X2 = pd.DataFrame([features], columns=[
                       "duration",
                       "flowpktspersecond",
                       "flowbytespersecond",
                       "mean_flowiat",
                       "std_flowiat",
                       "mean_active",
                       "pkt_var",
                       "iat_var",
                       "burst_rate"
                ]).fillna(0)

                pred = self.app_model.predict(self.app_scaler.transform(X2))[0]
                label = self.label_encoder.inverse_transform([pred])[0]
                probs=self.app_model.predict_proba(self.app_scaler.transform(X2))[0]
                for i,p in enumerate(probs):
                    self.logger.info(f"{self.label_encoder.classes_[i]}:{p:.2f}")
                

                self.logger.info(f"🔍 Traffic → {label}")

            except Exception as e:
                self.logger.error(f"❌ ML ERROR: {e}")
