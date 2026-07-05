import sys
import time
import threading
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from scapy.all import sniff, IP, TCP, UDP
except ImportError:
    print("\n[!] CRITICAL ERROR: 'scapy' library is missing.")
    print("Run: pip install scapy")
    sys.exit(1)

# Hook into the ryu modules
sys.path.append("ryu")
try:
    from feature_extractor import extract_features
    from decision_engine import classify
except ImportError:
    print("\n[!] ERROR: Ensure you run this from inside the inner sdn_ai_project directory.")
    sys.exit(1)

# -----------------------------------------------
# GLOBALS & CACHE
# -----------------------------------------------
# Store ongoing active connections
active_flows = {}
flow_lock = threading.Lock()

class MockFlowStat:
    def __init__(self, duration, packets, bytes_):
        self.duration_sec = int(duration)
        self.duration_nsec = int((duration - int(duration)) * 1e9)
        self.packet_count = packets
        self.byte_count = bytes_

def packet_callback(pkt):
    """Callback triggered on every live packet captured by Scapy."""
    if IP in pkt:
        src = pkt[IP].src
        dst = pkt[IP].dst
        proto = pkt[IP].proto
        pkt_len = len(pkt)
        timestamp = float(pkt.time)

        # Create directionless tuple
        flow_key = tuple(sorted([src, dst]) + [proto])

        with flow_lock:
            if flow_key not in active_flows:
                active_flows[flow_key] = {
                    "src": src, "dst": dst, "proto": proto,
                    "start_time": timestamp,
                    "last_seen": timestamp,
                    "packets": 1,
                    "bytes": pkt_len
                }
            else:
                active_flows[flow_key]["last_seen"] = timestamp
                active_flows[flow_key]["packets"] += 1
                active_flows[flow_key]["bytes"] += pkt_len

def ai_decision_ticker():
    """Background thread that acts like an OpenFlow Switch evaluating inactive flows"""
    global active_flows
    
    print("\n[+] 🤖 AI Processor Engine Active! Listening for live traffic...")
    print("-------------------------------------------------------------------------")
    
    while True:
        time.sleep(3) # Tick every 3 seconds
        
        current_time = time.time()
        flows_to_process = []
        
        # Safely extract finished flows
        with flow_lock:
            # We assume a connection is "complete" if no packets arrived in 2 seconds
            keys_to_delete = []
            for key, data in active_flows.items():
                if current_time - data["last_seen"] > 2.0:
                    flows_to_process.append(data)
                    keys_to_delete.append(key)
            
            for key in keys_to_delete:
                del active_flows[key]

        # Analyze extracted flows
        for data in flows_to_process:
            duration = max(data["last_seen"] - data["start_time"], 1.0)
            packets = data["packets"]
            bytes_ = data["bytes"]

            if packets < 3:
                continue # Skip random background noise pings
            
            stat = MockFlowStat(duration, packets, bytes_)
            features_dict = extract_features(stat)
            label, action = classify(features_dict)
            
            connection = f"{data['src']} <-> {data['dst']}"
            print(f"[LIVE] {connection:32} | {label:10} -> {action}".encode("cp1252", errors="ignore").decode("cp1252"))

if __name__ == "__main__":
    ticker_thread = threading.Thread(target=ai_decision_ticker, daemon=True)
    ticker_thread.start()

    print("[+] Setting up promiscuous network tap (This creates a CARBON COPY of data)")
    print("[*] Press Ctrl+C to stop sniffing...")
    
    try:
        # Sniff listens natively to active interface. store=False prevents RAM crashing over time!
        sniff(prn=packet_callback, store=False)
    except KeyboardInterrupt:
        print("\n[!] Shutting down Live Analyzer.")
