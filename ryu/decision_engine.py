import pickle
import pandas as pd
import os


class StringLabelModel:
    """Wraps a model trained on numeric labels so predict() returns original strings."""
    def __init__(self, model, label_encoder):
        self.model = model
        self.le = label_encoder

    def predict(self, X):
        return self.le.inverse_transform(self.model.predict(X))

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class _CustomUnpickler(pickle.Unpickler):
    """Redirects StringLabelModel lookup to this module instead of __main__."""
    def find_class(self, module, name):
        if name == 'StringLabelModel':
            return StringLabelModel
        return super().find_class(module, name)


# Load models safely from the models directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")

attack_model = _CustomUnpickler(open(os.path.join(MODELS_DIR, "hybrid_model.pkl"), "rb")).load()
attack_scaler = pickle.load(open(os.path.join(MODELS_DIR, "hybrid_scaler.pkl"), "rb"))

traffic_model = pickle.load(open(os.path.join(MODELS_DIR, "iscx_model.pkl"), "rb"))
traffic_scaler = pickle.load(open(os.path.join(MODELS_DIR, "iscx_scaler.pkl"), "rb"))
traffic_le = pickle.load(open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "rb"))

attack_cols = ["duration", "packet_count", "byte_count", "packet_rate", "byte_rate", "avg_packet_size"]

# 32-feature list matching the CURRENT trained iscx_model.pkl
traffic_cols = [
    # Core flow rate
    "duration", "flowpktspersecond", "flowbytespersecond",
    # Flow IAT
    "min_flowiat", "max_flowiat", "mean_flowiat", "std_flowiat",
    # Forward IAT
    "total_fiat", "min_fiat", "max_fiat", "mean_fiat",
    # Backward IAT
    "total_biat", "min_biat", "max_biat", "mean_biat",
    # Active/Idle windows
    "min_active", "mean_active", "max_active", "std_active",
    "min_idle", "mean_idle", "max_idle", "std_idle",
    # Engineered ratios
    "pkt_var", "burst_rate",
    "fwd_bwd_iat_ratio", "active_idle_ratio",
    "iat_range", "fiat_range", "biat_range",
    # Timing features
    "iat_std_ratio", "idle_window_count",
]

def classify(features_dict):
    # Layer 1: Attack detection
    df_attack = pd.DataFrame([features_dict["attack"]], columns=attack_cols)
    X1 = attack_scaler.transform(df_attack)
    attack_pred = attack_model.predict(X1)[0]

    if attack_pred == "Attack":
        return "Attack", "🚫 BLOCK"

    # Layer 2: Traffic classification QoS
    df_traffic = pd.DataFrame([features_dict["traffic"]], columns=traffic_cols)
    X2 = traffic_scaler.transform(df_traffic)
    traffic_pred_num = traffic_model.predict(X2)[0]

    # decode the integer to string like 'VOIP'
    traffic_pred = traffic_le.inverse_transform([traffic_pred_num])[0]
    label_str = str(traffic_pred).upper()

    if "VOIP" in label_str or "SKYPE" in label_str or "CHAT" in label_str:
        return traffic_pred, "📞 HIGH PRIORITY"
    elif "VIDEO" in label_str or "STREAMING" in label_str:
        return traffic_pred, "🎥 MEDIUM PRIORITY"
    elif "FT" in label_str or "FILE" in label_str or "P2P" in label_str:
        return traffic_pred, "📁 LOW PRIORITY"
    elif "BROWSING" in label_str or "HTTP" in label_str:
        return traffic_pred, "🌐 NORMAL"
    else:
        return traffic_pred, "🌐 NORMAL"
