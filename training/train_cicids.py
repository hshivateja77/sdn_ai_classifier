import os
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "duration","packet_count","byte_count",
    "packet_rate","byte_rate","avg_packet_size",
    "protocol","src_port","dst_port"
]

def load_dataset():
    folder = "../dataset/CICIDS2017/"
    files = [f for f in os.listdir(folder) if f.endswith(".csv")]

    df_list = []

    for file in files:
        path = os.path.join(folder, file)
        print(f"Loading: {file}")
        df_list.append(pd.read_csv(path))

    return pd.concat(df_list, ignore_index=True)


def train():

    df = load_dataset()

    # clean column names
    df.columns = df.columns.str.strip().str.lower()

    # feature mapping
    df["duration"] = df["flow duration"]
    df["packet_count"] = df["total fwd packets"] + df["total backward packets"]
    df["byte_count"] = df["total length of fwd packets"]

    df["packet_rate"] = df["flow packets/s"]
    df["byte_rate"] = df["flow bytes/s"]
    df["avg_packet_size"] = df["average packet size"]

    # synthetic fields
    df["protocol"] = 6
    df["src_port"] = 0
    df["dst_port"] = 0

    # CLEAN DATA (VERY IMPORTANT)
    X = df[FEATURES]
    X = X.replace([float("inf"), float("-inf")], 0)
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(0)

    y = df["label"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_scaled, y)

    os.makedirs("../models", exist_ok=True)

    pickle.dump(model, open("../models/cicids_model.pkl", "wb"))
    pickle.dump(scaler, open("../models/scaler.pkl", "wb"))

    print("✅ CICIDS MODEL TRAINED SUCCESSFULLY")


if __name__ == "__main__":
    train()
