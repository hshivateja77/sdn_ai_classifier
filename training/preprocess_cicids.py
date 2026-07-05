import pandas as pd
import os

def load_cicids(path="../dataset/CICIDS2017/"):
    files = [os.path.join(path, f) for f in os.listdir(path) if f.endswith(".csv")]
    df_list = []

    for f in files:
        print("Loading:", f)
        df = pd.read_csv(f)
        df_list.append(df)

    df = pd.concat(df_list, ignore_index=True)

    df.columns = df.columns.str.strip()

    df = df[[
        'Flow Duration',
        'Total Fwd Packets',
        'Total Length of Fwd Packets',
        'Flow Bytes/s',
        'Flow Packets/s',
        'Average Packet Size',
        'Protocol',
        'Label'
    ]]

    df.columns = [
        'flow_duration',
        'total_packets',
        'total_bytes',
        'bytes_per_second',
        'packets_per_second',
        'avg_packet_size',
        'protocol',
        'label'
    ]

    df.replace([float('inf'), -float('inf')], 0, inplace=True)
    df.fillna(0, inplace=True)

    # Binary classification
    df['label'] = df['label'].apply(lambda x: 0 if x == 'BENIGN' else 1)

    return df
