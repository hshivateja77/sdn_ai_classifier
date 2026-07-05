import sys
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Safely manage missing library exception
try:
    from scapy.all import PcapReader, IP
except ImportError:
    print("\n[!] CRITICAL ERROR: 'scapy' library is missing from your Windows Python environment!")
    print("[!] Please open your terminal and run: pip install scapy")
    sys.exit(1)

# Hook directly into the Ryu SDN AI modules seamlessly
sys.path.append("ryu")
try:
    from feature_extractor import extract_features
    from decision_engine import classify
except ImportError:
    print("\n[!] ERROR: Ensure you are running this script directly from the project root directory where the 'ryu' folder is located.")
    sys.exit(1)

class MockFlowStat:
    """Mocks an OpenFlow switch packet reply containing payload metrics"""
    def __init__(self, duration, packets, bytes_):
        self.duration_sec = int(duration)
        self.duration_nsec = int((duration - int(duration)) * 1e9)
        self.packet_count = packets
        self.byte_count = bytes_

def analyze_pcap(filepath):
    print(f"\n[+] Processing Wireshark PCAP: {filepath}")
    flows = {}

    try:
        # PcapReader loads iteratively. Very safe for large files over 1GB.
        for pkt in PcapReader(filepath):
            if IP in pkt:
                src = pkt[IP].src
                dst = pkt[IP].dst
                proto = pkt[IP].proto
                pkt_len = len(pkt)
                timestamp = float(pkt.time)
                
                # Make flow tracking directionless (e.g. tracking TCP 3-way handshakes together)
                flow_key = tuple(sorted([src, dst]) + [proto])
                
                if flow_key not in flows:
                    flows[flow_key] = {
                        "src": src, "dst": dst, "proto": proto,
                        "start_time": timestamp,
                        "end_time": timestamp,
                        "packets": 1,
                        "bytes": pkt_len
                    }
                else:
                    flows[flow_key]["end_time"] = timestamp
                    flows[flow_key]["packets"] += 1
                    flows[flow_key]["bytes"] += pkt_len
                    
        print(f"[*] Parsing complete. Found {len(flows)} unique network connections.")
        print("[*] Feeding raw PCAP connection logs straight into Ryu Controller AI...\n")
        print("-" * 80)
        
        # Analyze each extracted flow grouping sequence
        for num, (key, data) in enumerate(flows.items(), 1):
            
            # Scapy records precise timestamps, calculate difference for exact active routing time
            duration = max(data["end_time"] - data["start_time"], 1.0)
            packets = data["packets"]
            bytes_ = data["bytes"]
            
            # 1. Create pseudo switch telemetry object
            stat = MockFlowStat(duration, packets, bytes_)
            
            # 2. Extract precise DPI AI parameters natively as Ryu would
            features_dict = extract_features(stat)
            
            # 3. Pass features securely into your Multi-Layered Prediction engine
            label, action = classify(features_dict)
            
            # Display results formatted gracefully avoiding any Windows CP1252 emoji crash hazards
            connection = f"{data['src']} <-> {data['dst']}"
            print(f"[{num:03d}] {connection:32} | {label:10} -> {action}".encode("cp1252", errors="ignore").decode("cp1252"))

    except FileNotFoundError:
        print(f"[!] Error: Document '{filepath}' was not found in this folder.")
    except Exception as e:
        print(f"[!] Processing error during packet stream: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\n[+] Wireshark AI Router Evaluator")
        print("Usage: python pcap_analyzer.py <your_capture_file.pcap>")
    else:
        analyze_pcap(sys.argv[1])
