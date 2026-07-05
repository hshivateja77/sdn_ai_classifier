from scapy.all import PcapReader, PcapWriter
import sys

def crop_pcap(input_file, output_file, max_packets=500):
    print(f"[*] Extracting first {max_packets} packets from {input_file}...")
    try:
        writer = PcapWriter(output_file, append=False, sync=True)
        count = 0
        for pkt in PcapReader(input_file):
            writer.write(pkt)
            count += 1
            if count >= max_packets:
                break
        writer.close()
        print(f"[+] Successfully extracted {count} packets to {output_file}")
    except Exception as e:
        print(f"[!] Error: {e}")

if __name__ == "__main__":
    crop_pcap("traffic.pcap", "small_test.pcap", 500)
