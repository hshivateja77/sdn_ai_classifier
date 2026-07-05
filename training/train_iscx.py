import pandas as pd
import os
import pickle
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                               VotingClassifier)
from sklearn.preprocessing  import StandardScaler, LabelEncoder
from sklearn.metrics        import accuracy_score, classification_report
from sklearn.model_selection import train_test_split, GridSearchCV

from xgboost  import XGBClassifier
from lightgbm import LGBMClassifier

DATASET_PATH = "../dataset/ISCX/csv"

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD DATA  ── Improvement 2: use ALL time-window files (15s/30s/60s/120s)
# ═══════════════════════════════════════════════════════════════════════════════
all_data = []
for file in os.listdir(DATASET_PATH):
    if file.endswith(".csv"):
        print(f"  Loading: {file}")
        df_tmp = pd.read_csv(os.path.join(DATASET_PATH, file))
        df_tmp.columns = df_tmp.columns.str.strip().str.lower()
        all_data.append(df_tmp)

df = pd.concat(all_data, ignore_index=True)
print(f"\n✅ Total rows loaded from ALL time-window files: {len(df):,}")
print("Dataset shape:", df.shape)

# ═══════════════════════════════════════════════════════════════════════════════
# LABEL
# ═══════════════════════════════════════════════════════════════════════════════
label_col = [col for col in df.columns if "class" in col][0]

def clean_label(label):
    if pd.isna(label): return None
    label = str(label).upper().replace("VPN-", "")
    if label in ["VPN", "NON-VPN"]: return None
    return label

df["label"] = df[label_col].apply(clean_label)
df = df.dropna(subset=["label"])

# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING  ── must match ryu/feature_extractor.py formulas exactly
# ═══════════════════════════════════════════════════════════════════════════════
import numpy as np

df["pkt_var"]    = df["flowbytespersecond"] / (df["flowpktspersecond"] + 1.0)
df["iat_var"]    = df["mean_flowiat"]
df["burst_rate"] = df["flowpktspersecond"] / np.log(df["flowbytespersecond"].clip(lower=1) + 2)

df["fwd_bwd_iat_ratio"] = df["mean_fiat"]   / (df["mean_biat"]   + 1.0)
df["active_idle_ratio"] = df["mean_active"] / (df["mean_idle"]   + 1.0)
df["iat_range"]         = df["max_flowiat"] - df["min_flowiat"]
df["fiat_range"]        = df["max_fiat"]    - df["min_fiat"]
df["biat_range"]        = df["max_biat"]    - df["min_biat"]

# ── Improvement 3a: iat_std_ratio ─────────────────────────────────────────────
# High for BROWSING (very irregular timing).
# Low for STREAMING (very regular fixed-interval timing).
df["iat_std_ratio"]     = df["std_flowiat"] / (df["mean_flowiat"] + 1.0)

# ── Improvement 3b: idle_window_count ────────────────────────────────────────
# Estimates how many idle "pauses" exist in the flow.
# P2P has many irregular idle gaps; STREAMING has almost none.
df["idle_window_count"] = df["total_biat"] / (df["mean_biat"] + 1.0)

print("\nLabel distribution (FULL dataset, before balancing):")
print(df["label"].value_counts())

# ═══════════════════════════════════════════════════════════════════════════════
# FEATURES  ── 32 total (30 original + 2 new timing features)
# ═══════════════════════════════════════════════════════════════════════════════
FEATURES = [
    # Core flow rate
    "duration", "flowpktspersecond", "flowbytespersecond",
    # Flow-level IAT
    "min_flowiat", "max_flowiat", "mean_flowiat", "std_flowiat",
    # Forward IAT
    "total_fiat", "min_fiat", "max_fiat", "mean_fiat",
    # Backward IAT
    "total_biat", "min_biat", "max_biat", "mean_biat",
    # Active / Idle windows
    "min_active", "mean_active", "max_active", "std_active",
    "min_idle",   "mean_idle",   "max_idle",   "std_idle",
    # Original engineered ratios
    "pkt_var", "burst_rate",
    "fwd_bwd_iat_ratio", "active_idle_ratio",
    "iat_range", "fiat_range", "biat_range",
    # Improvement 3 — two new features
    "iat_std_ratio",        # timing irregularity (BROWSING=high, STREAMING=low)
    "idle_window_count",    # idle gap count     (P2P=high,  STREAMING=low)
]

X = df[FEATURES].fillna(0).replace([np.inf, -np.inf], 0)

# IQR outlier clipping per column
for col in X.columns:
    q1  = X[col].quantile(0.01)
    q99 = X[col].quantile(0.99)
    X[col] = X[col].clip(q1, q99)

y = df["label"]

# Label encoding
le        = LabelEncoder()
y_encoded = le.fit_transform(y)

print("\nFinal class distribution passed to models:")
for cls, cnt in zip(*np.unique(y, return_counts=True)):
    print(f"  {cls:<12} {cnt:6,}")

# Scaling
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train / test split (stratified to respect class proportions)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ═══════════════════════════════════════════════════════════════════════════════
# IMPROVEMENT 4 — GridSearchCV  on a 30k subset to find best RF params
# (This runs first so the tuned RF is used inside the Stacking Classifier)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  🔍 GridSearchCV Hyperparameter Tuning (RF on 30k subset)")
print("="*60)

GRID_SAMPLE = 30000
idx          = np.random.choice(len(X_train), min(GRID_SAMPLE, len(X_train)), replace=False)
X_gs, y_gs   = X_train[idx], y_train[idx]

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth":    [15,  25,  None],
    "min_samples_split": [2, 5],
}
grid_search = GridSearchCV(
    RandomForestClassifier(
        # Improvement 1: class_weight='balanced' instead of undersampling
        class_weight="balanced",
        n_jobs=-1, random_state=42
    ),
    param_grid,
    cv=3, scoring="accuracy", n_jobs=-1, verbose=1
)
grid_search.fit(X_gs, y_gs)
print(f"\n  ✅ Best RF params: {grid_search.best_params_}")
print(f"  ✅ Best CV score:  {grid_search.best_score_ * 100:.2f}%\n")
best_rf_params = grid_search.best_params_

# ═══════════════════════════════════════════════════════════════════════════════
# INDIVIDUAL MODELS  ── all use class_weight='balanced' (Improvement 1)
# ═══════════════════════════════════════════════════════════════════════════════
rf = RandomForestClassifier(
    **best_rf_params,
    class_weight="balanced",
    n_jobs=-1, random_state=42
)
et = ExtraTreesClassifier(
    n_estimators=200, max_depth=25,
    class_weight="balanced",
    n_jobs=-1, random_state=42
)
xgb = XGBClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=8,
    subsample=0.8, colsample_bytree=0.8,
    use_label_encoder=False, eval_metric="mlogloss",
    n_jobs=-1, random_state=42
)
lgb = LGBMClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=8,
    class_weight="balanced",
    n_jobs=-1, random_state=42
)

base_models = {
    "RandomForest": rf,
    "ExtraTrees":   et,
    "XGBoost":      xgb,
    "LightGBM":     lgb,
}

best_model = None
best_acc   = 0.0
best_name  = ""

print("=" * 60)
print("  TRAINING INDIVIDUAL MODELS")
print("=" * 60)
for name, model in base_models.items():
    print(f"\n🔧 Training {name}...")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc  = accuracy_score(y_test, pred)
    print(f"  ✅ {name} Accuracy: {acc * 100:.4f}%")
    print(classification_report(y_test, pred, target_names=le.classes_, digits=4))
    if acc > best_acc:
        best_acc   = acc
        best_name  = name
        best_model = model


# ═══════════════════════════════════════════════════════════════════════════════
# SOFT VOTING ENSEMBLE
# ═══════════════════════════════════════════════════════════════════════════════
print("\n🔧 Training Soft VotingClassifier (RF + ET + XGB + LGB)...")
voting = VotingClassifier(
    estimators=[("rf", rf), ("et", et), ("xgb", xgb), ("lgb", lgb)],
    voting="soft", n_jobs=-1
)
voting.fit(X_train, y_train)
vote_pred = voting.predict(X_test)
vote_acc  = accuracy_score(y_test, vote_pred)
print(f"  ✅ VotingClassifier Accuracy: {vote_acc * 100:.4f}%")
if vote_acc > best_acc:
    best_acc   = vote_acc
    best_name  = "VotingClassifier"
    best_model = voting

# ═══════════════════════════════════════════════════════════════════════════════
# FINAL RESULT
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  MODEL COMPARISON DONE")
print(f"  🏆 Best Model: {best_name}")
print(f"  🎯 Best Accuracy: {best_acc * 100:.4f}%")
print("="*60)

os.makedirs("../models", exist_ok=True)
pickle.dump(best_model, open("../models/iscx_model.pkl",    "wb"))
pickle.dump(scaler,     open("../models/iscx_scaler.pkl",   "wb"))
pickle.dump(le,         open("../models/label_encoder.pkl", "wb"))
print("\n  ✅ Best model + scaler + label encoder saved successfully")
