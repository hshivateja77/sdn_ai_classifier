import os
import pandas as pd
import numpy as np
import pickle
import warnings
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# LAYER 1: Attack Detection (CICIDS2017 dataset)
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_layer1_attacks():
    print("\n" + "="*60)
    print(" [+] LAYER 1: Intrusion / Attack Detection")
    print("="*60)

    data_path = "dataset/CICIDS2017/"
    files = [f for f in os.listdir(data_path) if f.endswith(".csv")]

    if not files:
        print("[!] No CICIDS datasets found.")
        return

    print(f"[*] Loading {files[0]} ...")
    df = pd.read_csv(os.path.join(data_path, files[0]))
    df.columns = df.columns.str.strip().str.lower()

    # Map raw CICIDS column names to the 6 attack feature names
    df["duration"]        = df["flow duration"]
    df["packet_count"]    = df["total fwd packets"] + df["total backward packets"]
    df["byte_count"]      = df["total length of fwd packets"]
    df["packet_rate"]     = df["flow packets/s"]
    df["byte_rate"]       = df["flow bytes/s"]
    df["avg_packet_size"] = df["average packet size"]

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    test_df = df.sample(n=min(5000, len(df)), random_state=42)

    FEATURES = ["duration", "packet_count", "byte_count",
                "packet_rate", "byte_rate", "avg_packet_size"]
    X      = test_df[FEATURES]
    y_true = test_df["label"].apply(lambda x: "Attack" if x != "BENIGN" else "Normal")

    model  = pickle.load(open("models/hybrid_model.pkl",  "rb"))
    scaler = pickle.load(open("models/hybrid_scaler.pkl", "rb"))

    X_scaled = scaler.transform(X)
    y_pred   = model.predict(X_scaled)

    acc = accuracy_score(y_true, y_pred)
    print(f"\n  ✅ Attack Detection Accuracy : {acc * 100:.2f}%\n")
    print(classification_report(y_true, y_pred))


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 2: Traffic QoS Classification (ISCX dataset — all 30 features)
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_layer2_traffic():
    print("\n" + "="*60)
    print(" [+] LAYER 2: QoS Traffic Classification (30 features)")
    print("="*60)

    data_path = "dataset/ISCX/csv/B_TimeBasedFeatures-Dataset-120s-AllinOne.csv"
    if not os.path.exists(data_path):
        print("[!] ISCX Dataset not found.")
        return

    print("[*] Loading ISCX dataset ...")
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip().str.lower()

    # ── Label cleaning (must match train_iscx.py) ─────────────────────────────
    label_col = [col for col in df.columns if "class" in col][0]
    def clean_label(label):
        if pd.isna(label): return None
        label = str(label).upper().replace("VPN-", "")
        if label in ["VPN", "NON-VPN"]: return None
        return label

    df["clean_label"] = df[label_col].apply(clean_label)
    df = df.dropna(subset=["clean_label"])

    # ── Engineered features (MUST match train_iscx.py formulas) ──────────────
    df["pkt_var"]           = df["flowbytespersecond"] / (df["flowpktspersecond"] + 1.0)
    df["iat_var"]           = df["mean_flowiat"]
    df["burst_rate"]        = df["flowpktspersecond"] / np.log(df["flowbytespersecond"].clip(lower=1) + 2)
    df["fwd_bwd_iat_ratio"] = df["mean_fiat"]    / (df["mean_biat"]    + 1.0)
    df["active_idle_ratio"] = df["mean_active"]  / (df["mean_idle"]    + 1.0)
    df["iat_range"]         = df["max_flowiat"]  - df["min_flowiat"]
    df["fiat_range"]        = df["max_fiat"]     - df["min_fiat"]
    df["biat_range"]        = df["max_biat"]     - df["min_biat"]
    df["iat_std_ratio"]     = df["std_flowiat"] / (df["mean_flowiat"] + 1.0)
    df["idle_window_count"] = df["total_biat"] / (df["mean_biat"] + 1.0)

    # ── 32 features exactly matching train_iscx.py FEATURES list ─────────────
    FEATURES = [
        "duration", "flowpktspersecond", "flowbytespersecond",
        "min_flowiat", "max_flowiat", "mean_flowiat", "std_flowiat",
        "total_fiat", "min_fiat", "max_fiat", "mean_fiat",
        "total_biat", "min_biat", "max_biat", "mean_biat",
        "min_active", "mean_active", "max_active", "std_active",
        "min_idle",   "mean_idle",   "max_idle",   "std_idle",
        "pkt_var", "burst_rate",
        "fwd_bwd_iat_ratio", "active_idle_ratio",
        "iat_range", "fiat_range", "biat_range",
        "iat_std_ratio", "idle_window_count",
    ]

    test_df  = df.sample(n=min(5000, len(df)), random_state=99)
    X        = test_df[FEATURES].fillna(0).replace([np.inf, -np.inf], 0)
    y_true_raw = test_df["clean_label"]

    model  = pickle.load(open("models/iscx_model.pkl",    "rb"))
    scaler = pickle.load(open("models/iscx_scaler.pkl",   "rb"))
    le     = pickle.load(open("models/label_encoder.pkl", "rb"))

    valid_mask = y_true_raw.isin(le.classes_)
    X          = X[valid_mask]
    y_true_raw = y_true_raw[valid_mask]
    y_true     = le.transform(y_true_raw)

    X_scaled = scaler.transform(X)
    y_pred   = model.predict(X_scaled)

    acc = accuracy_score(y_true, y_pred)
    print(f"\n  ✅ QoS Classification Accuracy : {acc * 100:.2f}%\n")
    print(classification_report(y_true, y_pred, target_names=le.classes_))

    # ── Per-class breakdown ───────────────────────────────────────────────────
    print("\n  📊 Confusion Matrix (rows=True, cols=Predicted):")
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
    print(cm_df.to_string())


# ─────────────────────────────────────────────────────────────────────────────
# IMPROVEMENT SUGGESTIONS
# ─────────────────────────────────────────────────────────────────────────────
def print_improvement_tips(l1_acc, l2_acc):
    print("\n" + "="*60)
    print(" [+] IMPROVEMENT ROADMAP")
    print("="*60)

    tips = []
    if l1_acc < 0.97:
        tips.append("  🔴 Layer 1 < 97%: Try SMOTE oversampling instead of undersampling in train_hybrid.py")
        tips.append("  🔴 Layer 1: Add 'flow duration' + 'syn_flag_count' to attack features (CICIDS has them)")
    if l2_acc < 0.94:
        tips.append("  🟡 Layer 2 < 94%: Enable GridSearchCV hyperparameter tuning in train_iscx.py")
        tips.append("  🟡 Layer 2: Add PacketIn real-timestamp IAT values (fwd_iats cache in ryu_app.py)")
    if l2_acc < 0.97:
        tips.append("  🟡 Layer 2: Use class_weight='balanced' instead of undersampling to keep more data")
    if l1_acc >= 0.97 and l2_acc >= 0.94:
        tips.append("  🟢 Both layers are performing well! Consider adding VOIP/streaming test traffic.")

    for tip in tips:
        print(tip)
    print()


if __name__ == "__main__":
    l1_acc = l2_acc = 0.0
    try:
        evaluate_layer1_attacks()
    except Exception as e:
        print(f"[!] Layer 1 evaluation error: {e}")

    try:
        evaluate_layer2_traffic()
    except Exception as e:
        print(f"[!] Layer 2 evaluation error: {e}")
