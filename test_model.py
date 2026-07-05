import pandas as pd
import numpy as np
import sys
import warnings

# Ignore sklearn warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Hook into the ryu SDN modules
sys.path.append("ryu")
from feature_extractor import extract_features
from decision_engine import classify

class MockFlowStat:
    """Mocks an OpenFlow stats reply to simulate live packets hitting the SDN"""
    def __init__(self, duration, packets, bytes_):
        self.duration_sec = int(duration)
        self.duration_nsec = int((duration - int(duration)) * 1e9)
        self.packet_count = packets
        self.byte_count = bytes_

print("\n[+] Starting End-to-End SDN Artificial Intelligence Simulation...")

try:
    # Load raw telemetry data
    df = pd.read_csv("dataset/ISCX/csv/B_TimeBasedFeatures-Dataset-120s-AllinOne.csv")
    df.columns = df.columns.str.lower()
    
    # Grab 10 random sessions
    X_sample = df.sample(10, random_state=42).reset_index(drop=True)
    
    for i, row in X_sample.iterrows():
        duration = row["duration"] if row["duration"] > 0 else 1.0
        
        # Reverse engineer the raw counts from the dataset rates
        packets = max(1, int(row["flowpktspersecond"] * duration))
        bytes_ = max(1, int(row["flowbytespersecond"] * duration))
        
        # 1. SDN Switch issues packet stat reply
        stat = MockFlowStat(duration, packets, bytes_)
        
        # 2. Controller extracts features dynamically
        features_dict = extract_features(stat)
        
        # 3. Decision Engine evaluates Layer 1 (Attack) and Layer 2 (QoS)
        label, action = classify(features_dict)
        
        print(f"Flow {i+1} [Pkt: {packets:5d} | Bytes: {bytes_:8d}]: {label:10} -> {action}".encode("cp1252", errors="ignore").decode("cp1252"))

except Exception as e:
    import traceback
    traceback.print_exc()

