"""
train_iscx_fast.py  ── Quick 3-minute model rebuild
Run this to get a working model immediately when iscx_model.pkl is corrupted.
After this works, run train_iscx.py for the full accuracy-optimized version.
"""
import pandas as pd
import os, pickle, warnings
import numpy as np
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

DATASET_PATH = "../dataset/ISCX/csv"

print("📂 Loading ISCX data (fast subset)...")
all_data = []
for file in os.listdir(DATASET_PATH):
    if file.endswith(".csv"):
        df_tmp = pd.read_csv(os.path.join(DATASET_PATH, file))
        df_tmp.columns = df_tmp.columns.str.strip().str.lower()
        all_data.append(df_tmp)

df = pd.concat(all_data, ignore_index=True)
print(f"✅ Loaded {len(df):,} rows from {len(all_data)} files")

# Label
label_col = [col for col in df.columns if "class" in col][0]
def clean_label(label):
    if pd.isna(label): return None
    label = str(label).upper().replace("VPN-", "")
    if label in ["VPN", "NON-VPN"]: return None
    return label

df["label"] = df[label_col].apply(clean_label)
df = df.dropna(subset=["label"])

# Engineered features
df["pkt_var"]           = df["flowbytespersecond"] / (df["flowpktspersecond"] + 1.0)
df["iat_var"]           = df["mean_flowiat"]
df["burst_rate"]        = df["flowpktspersecond"] / np.log(df["flowbytespersecond"].clip(lower=1) + 2)
df["fwd_bwd_iat_ratio"] = df["mean_fiat"]   / (df["mean_biat"]   + 1.0)
df["active_idle_ratio"] = df["mean_active"] / (df["mean_idle"]   + 1.0)
df["iat_range"]         = df["max_flowiat"] - df["min_flowiat"]
df["fiat_range"]        = df["max_fiat"]    - df["min_fiat"]
df["biat_range"]        = df["max_biat"]    - df["min_biat"]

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
]

X = df[FEATURES].fillna(0).replace([np.inf, -np.inf], 0)
y = df["label"]

print("\nLabel distribution:")
print(y.value_counts())

le        = LabelEncoder()
y_encoded = le.fit_transform(y)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print("\n🔧 Training RandomForest (fast settings)...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)
model.fit(X_train, y_train)
pred = model.predict(X_test)
acc  = accuracy_score(y_test, pred)

print(f"\n✅ Accuracy: {acc * 100:.2f}%")
print(classification_report(y_test, pred, target_names=le.classes_))

os.makedirs("../models", exist_ok=True)
pickle.dump(model,  open("../models/iscx_model.pkl",    "wb"))
pickle.dump(scaler, open("../models/iscx_scaler.pkl",   "wb"))
pickle.dump(le,     open("../models/label_encoder.pkl", "wb"))
print("\n✅ Model saved! You can now start ryu-manager.")
print("   Run train_iscx.py later for the full accuracy-optimized version.")
