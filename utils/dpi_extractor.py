from scapy.all import rdpcap
import numpy as np

def extract_dpi_features(pcap_file="traffic.pcap"):
    try:
        packets = rdpcap(pcap_file)

        if len(packets) < 2:
            return None

        sizes = [len(p) for p in packets]
        times = [p.time for p in packets]

        duration = times[-1] - times[0]
        total_packets = len(packets)
        total_bytes = sum(sizes)
        avg_size = np.mean(sizes)

        return [duration, total_packets, total_bytes, avg_size]

    except:
        return None
