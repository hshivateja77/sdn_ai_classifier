import pandas as pd
import os

def load_iscx(path="../dataset/ISCX/"):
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
        'Total Packets',
        'Total Bytes',
        'Bytes/s',
        'Packets/s',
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

    # Map labels
    def map_label(x):
        x = str(x).lower()
        if "stream" in x:
            return "Video"
        elif "voip" in x:
            return "VoIP"
        elif "file" in x or "ftp" in x:
            return "File"
        else:
            return "Web"

    df['label'] = df['label'].apply(map_label)

    return df
