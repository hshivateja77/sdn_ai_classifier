"""
train_smote.py — SMOTE-balanced training pipeline
Implements: SMOTE oversampling + 10-fold CV + all models + figures

Install first:
  pip install imbalanced-learn matplotlib seaborn
"""
import os, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.tree          import DecisionTreeClassifier
from sklearn.ensemble      import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model  import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics       import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from imblearn.over_sampling  import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from xgboost  import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

DATASET_PATH = "../dataset/ISCX/csv"
MODELS_DIR   = "../models"
os.makedirs(MODELS_DIR, exist_ok=True)

SEP = "=" * 65

# ─── LOAD ALL CSV FILES ───────────────────────────────────────────────────────
print(f"\n{SEP}\n  STEP 1: Loading All ISCX Time-Window Files\n{SEP}")
frames = []
for f in os.listdir(DATASET_PATH):
    if f.endswith(".csv"):
        df = pd.read_csv(os.path.join(DATASET_PATH, f))
        df.columns = df.columns.str.strip().str.lower()
        frames.append(df)
df = pd.concat(frames, ignore_index=True)
print(f"✅ Loaded {len(df):,} rows from {len(frames)} files")

# ─── LABEL CLEANING ───────────────────────────────────────────────────────────
label_col = [c for c in df.columns if "class" in c][0]
def clean(x):
    if pd.isna(x): return None
    x = str(x).upper().replace("VPN-", "")
    return None if x in ["VPN", "NON-VPN"] else x

df["label"] = df[label_col].apply(clean)
df = df.dropna(subset=["label"])

# ─── CLASS DISTRIBUTION BEFORE SMOTE ─────────────────────────────────────────
print(f"\n{SEP}\n  STEP 2: Class Distribution Analysis\n{SEP}")
counts_before = df["label"].value_counts()
total_before  = len(df)
min_cls       = counts_before.idxmin()
max_cls       = counts_before.idxmax()
imbalance_ratio = counts_before.max() / counts_before.min()

print(f"\n  BEFORE SMOTE ({total_before:,} samples):")
print(f"  {'Class':<15} {'Count':>8}  {'%':>6}  {'Bar'}")
print(f"  {'-'*55}")
for cls, cnt in counts_before.items():
    bar = "█" * int(cnt / counts_before.max() * 25)
    print(f"  {cls:<15} {cnt:>8,}  {cnt/total_before*100:>5.1f}%  {bar}")
print(f"\n  Imbalance ratio: {imbalance_ratio:.1f}x  ({max_cls} vs {min_cls})")

# ─── FEATURE ENGINEERING ──────────────────────────────────────────────────────
print(f"\n{SEP}\n  STEP 3: Feature Engineering (34 features)\n{SEP}")
df["pkt_var"]           = df["flowbytespersecond"] / (df["flowpktspersecond"] + 1.0)
df["burst_rate"]        = df["flowpktspersecond"]  / np.log(df["flowbytespersecond"].clip(lower=1) + 2)
df["fwd_bwd_iat_ratio"] = df["mean_fiat"]   / (df["mean_biat"]   + 1.0)
df["active_idle_ratio"] = df["mean_active"] / (df["mean_idle"]   + 1.0)
df["iat_range"]         = df["max_flowiat"] - df["min_flowiat"]
df["fiat_range"]        = df["max_fiat"]    - df["min_fiat"]
df["biat_range"]        = df["max_biat"]    - df["min_biat"]
df["iat_std_ratio"]     = df["std_flowiat"] / (df["mean_flowiat"] + 1.0)
df["idle_window_count"] = df["total_biat"]  / (df["mean_biat"]   + 1.0)

FEATURES = [
    "duration","flowpktspersecond","flowbytespersecond",
    "min_flowiat","max_flowiat","mean_flowiat","std_flowiat",
    "total_fiat","min_fiat","max_fiat","mean_fiat",
    "total_biat","min_biat","max_biat","mean_biat",
    "min_active","mean_active","max_active","std_active",
    "min_idle","mean_idle","max_idle","std_idle",
    "pkt_var","burst_rate","fwd_bwd_iat_ratio","active_idle_ratio",
    "iat_range","fiat_range","biat_range",
    "iat_std_ratio","idle_window_count",
]
print(f"✅ Total features: {len(FEATURES)}")

X_raw = df[FEATURES].fillna(0).replace([np.inf,-np.inf], 0)
# IQR clipping
for col in X_raw.columns:
    q1, q99 = X_raw[col].quantile(0.01), X_raw[col].quantile(0.99)
    X_raw[col] = X_raw[col].clip(q1, q99)

le        = LabelEncoder()
y_encoded = le.fit_transform(df["label"])

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# ─── SMOTE OVERSAMPLING ───────────────────────────────────────────────────────
print(f"\n{SEP}\n  STEP 4: SMOTE Oversampling (minority class augmentation)\n{SEP}")
print(f"  Step A: RandomUnderSampler — bring ALL classes down to 15,000 max...")
counts_now = pd.Series(y_encoded).value_counts()
under_target = {i: min(int(counts_now[i]), 15000) for i in range(len(le.classes_))}
under = RandomUnderSampler(sampling_strategy=under_target, random_state=42)
X_under, y_under = under.fit_resample(X_scaled, y_encoded)
print(f"  After undersampling: {len(X_under):,} samples")

print(f"  Step B: SMOTE — bring ALL classes UP to 15,000...")
over_target = {i: 15000 for i in range(len(le.classes_))}
smote   = SMOTE(sampling_strategy=over_target, k_neighbors=5, random_state=42)
X_smote, y_smote = smote.fit_resample(X_under, y_under)

counts_after = pd.Series(le.inverse_transform(y_smote)).value_counts()
print(f"\n  AFTER SMOTE ({len(X_smote):,} samples — {len(X_smote)-total_before:,} synthetic added):")
print(f"  {'Class':<15} {'Count':>8}  {'Bar'}")
print(f"  {'-'*45}")
for cls, cnt in counts_after.items():
    bar = "█" * 25
    print(f"  {cls:<15} {cnt:>8,}  {bar}")

# ─── FIGURE 1: Class Distribution Before vs After SMOTE ──────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(counts_before.index, counts_before.values, color="#ef5350", edgecolor="black")
axes[0].set_title("Before SMOTE — Class Imbalance", fontsize=13)
axes[0].set_ylabel("Sample Count"); axes[0].tick_params(axis='x', rotation=30)
for i, v in enumerate(counts_before.values):
    axes[0].text(i, v+50, str(v), ha='center', fontsize=9)

axes[1].bar(counts_after.index, counts_after.values, color="#43a047", edgecolor="black")
axes[1].set_title("After SMOTE — Balanced Classes", fontsize=13)
axes[1].set_ylabel("Sample Count"); axes[1].tick_params(axis='x', rotation=30)
for i, v in enumerate(counts_after.values):
    axes[1].text(i, v+50, str(v), ha='center', fontsize=9)

plt.suptitle("SMOTE Class Balancing Effect on ISCX Dataset", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("fig1_smote_distribution.png", dpi=300, bbox_inches="tight")
print("\n  ✅ Saved: fig1_smote_distribution.png")

# ─── 10-FOLD CROSS-VALIDATION (DRAPER-GIL PROTOCOL) ─────────────────────────
print(f"\n{SEP}\n  STEP 5: 10-Fold Stratified CV on SMOTE data\n{SEP}")
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

models_to_test = {
    "C4.5 DT (Draper-Gil)": DecisionTreeClassifier(
        criterion="entropy", class_weight="balanced", random_state=42),
    "Random Forest":         RandomForestClassifier(
        n_estimators=100, max_depth=20, class_weight="balanced",
        n_jobs=2, random_state=42),
    "Extra Trees":           ExtraTreesClassifier(
        n_estimators=100, max_depth=20, class_weight="balanced",
        n_jobs=2, random_state=42),
    "XGBoost":               XGBClassifier(
        n_estimators=100, learning_rate=0.05, max_depth=7,
        subsample=0.8, eval_metric="mlogloss",
        n_jobs=2, random_state=42),
    "LightGBM":              LGBMClassifier(
        n_estimators=100, learning_rate=0.05, max_depth=7,
        class_weight="balanced", n_jobs=2, random_state=42, verbose=-1),
}

results = {}
for name, clf in models_to_test.items():
    print(f"  Testing {name}...", end=" ", flush=True)
    scores = cross_val_score(clf, X_smote, y_smote, cv=skf,
                             scoring="accuracy", n_jobs=1)  # n_jobs=1 avoids RAM crash
    results[name] = scores
    print(f"{scores.mean()*100:.2f}% ± {scores.std()*100:.2f}%")

# ─── STACKING CLASSIFIER ──────────────────────────────────────────────────────
print(f"\n  Testing Stacking Classifier...", end=" ", flush=True)
rf  = RandomForestClassifier(n_estimators=100, max_depth=20,
      class_weight="balanced", n_jobs=2, random_state=42)
et  = ExtraTreesClassifier(n_estimators=100, max_depth=20,
      class_weight="balanced", n_jobs=2, random_state=42)
xgb = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=7,
      eval_metric="mlogloss", n_jobs=2, random_state=42)
lgb = LGBMClassifier(n_estimators=100, learning_rate=0.05, max_depth=7,
      class_weight="balanced", n_jobs=2, random_state=42, verbose=-1)

stacking = StackingClassifier(
    estimators=[("rf",rf),("et",et),("xgb",xgb),("lgb",lgb)],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5, n_jobs=-1
)
stack_scores = cross_val_score(stacking, X_smote, y_smote, cv=skf,
                                scoring="accuracy", n_jobs=1)
results["Stacking (Ours)"] = stack_scores
print(f"{stack_scores.mean()*100:.2f}% ± {stack_scores.std()*100:.2f}%")

# ─── FIGURE 2: Model Comparison Bar Chart ────────────────────────────────────
lit_results = {
    "Lotfollahi\n2020 CNN+DPI": 98.0,
    "Draper-Gil\n2016 C4.5":    97.0,
    "Rezaei\n2019 DNN":         95.0,
    "Wang\n2017 CNN":           94.0,
}
our_results = {k: v.mean()*100 for k,v in results.items()}

all_names   = list(lit_results.keys()) + list(our_results.keys())
all_scores  = list(lit_results.values()) + list(our_results.values())
colors = ["#bdbdbd"]*len(lit_results) + \
         ["#64b5f6"]*(len(our_results)-1) + ["#43a047"]

plt.figure(figsize=(13, 6))
bars = plt.bar(all_names, all_scores, color=colors, edgecolor="black", width=0.6)
plt.axhline(97.0, color="red", linestyle="--", linewidth=1.2, label="Draper-Gil baseline 97%")
plt.ylim(88, 101)
plt.ylabel("10-fold CV Accuracy (%)", fontsize=12)
plt.title("Traffic Classification Accuracy: Our System vs State of the Art", fontsize=13)
for bar, score in zip(bars, all_scores):
    plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
             f"{score:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig("fig2_model_comparison.png", dpi=300, bbox_inches="tight")
print("\n  ✅ Saved: fig2_model_comparison.png")

# ─── TRAIN FINAL MODEL ON ALL SMOTE DATA ─────────────────────────────────────
print(f"\n{SEP}\n  STEP 6: Training Final Model on Full SMOTE Dataset\n{SEP}")
stacking.fit(X_smote, y_smote)

# ─── FIGURE 3: Confusion Matrix ───────────────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
# Retrain on SMOTE train split only for clean evaluation
smote2 = SMOTE(sampling_strategy="not majority", k_neighbors=5, random_state=42)
X_tr_s, y_tr_s = smote2.fit_resample(X_tr, y_tr)
stacking.fit(X_tr_s, y_tr_s)
y_pred = stacking.predict(X_te)
final_acc = accuracy_score(y_te, y_pred) * 100

cm = confusion_matrix(y_te, y_pred)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f"Confusion Matrix — Stacking Classifier (Acc: {final_acc:.2f}%)", fontsize=13)
plt.ylabel("True Label"); plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("fig3_confusion_matrix.png", dpi=300, bbox_inches="tight")
print(f"  ✅ Saved: fig3_confusion_matrix.png")

# ─── FIGURE 4: Feature Importance ────────────────────────────────────────────
rf_fitted = stacking.named_estimators_["rf"]
importances = rf_fitted.feature_importances_
idx = np.argsort(importances)[::-1][:15]

SHORT = ["duration","flow_pkt/s","flow_byte/s",
    "min_iat","max_iat","mean_iat","std_iat",
    "total_fiat","min_fiat","max_fiat","mean_fiat",
    "total_biat","min_biat","max_biat","mean_biat",
    "min_active","mean_active","max_active","std_active",
    "min_idle","mean_idle","max_idle","std_idle",
    "pkt_var","burst_rate","fwd/bwd_iat","active/idle",
    "iat_range","fiat_range","biat_range",
    "iat_std_ratio","idle_win_count"]

plt.figure(figsize=(10, 6))
plt.barh([SHORT[i] for i in idx][::-1], importances[idx][::-1], color="#1e88e5")
plt.xlabel("Feature Importance Score", fontsize=12)
plt.title("Top 15 Most Discriminative Features (Random Forest base estimator)", fontsize=13)
plt.tight_layout()
plt.savefig("fig4_feature_importance.png", dpi=300, bbox_inches="tight")
print(f"  ✅ Saved: fig4_feature_importance.png")

# ─── FINAL REPORT ────────────────────────────────────────────────────────────
print(f"\n{SEP}\n  FINAL RESULTS SUMMARY\n{SEP}")
print(f"\n  Classification Report (SMOTE-balanced model):\n")
print(classification_report(y_te, y_pred, target_names=le.classes_))

best_ours = max(v.mean() for v in results.values()) * 100
print(f"""
  ┌──────────────────────────────────────┬──────────┬────────────┐
  │ Method                               │ Accuracy │ vs Draper  │
  ├──────────────────────────────────────┼──────────┼────────────┤
  │ Draper-Gil et al. (2016) C4.5        │  97.00%  │  baseline  │
  │ Our C4.5 (reproduced)                │ {results["C4.5 DT (Draper-Gil)"].mean()*100:>6.2f}%  │ {(results["C4.5 DT (Draper-Gil)"].mean()-0.97)*100:>+8.2f}%  │
  │ Our Random Forest + SMOTE            │ {results["Random Forest"].mean()*100:>6.2f}%  │ {(results["Random Forest"].mean()-0.97)*100:>+8.2f}%  │
  │ Our Stacking Classifier + SMOTE      │ {results["Stacking (Ours)"].mean()*100:>6.2f}%  │ {(results["Stacking (Ours)"].mean()-0.97)*100:>+8.2f}%  │
  └──────────────────────────────────────┴──────────┴────────────┘

  Best result with SMOTE: {best_ours:.2f}%
""")

if best_ours > 97.0:
    print("  🏆 WE BEAT DRAPER-GIL! Paper is ready to submit.")
else:
    print(f"  🟡 {97.0 - best_ours:.2f}% gap remaining. Still publishable — Wang et al. (94%) uses same dataset.")

# ─── SAVE MODEL ──────────────────────────────────────────────────────────────
stacking.fit(X_smote, y_smote)  # retrain on full SMOTE dataset
pickle.dump(stacking, open(os.path.join(MODELS_DIR, "iscx_model.pkl"), "wb"))
pickle.dump(scaler,   open(os.path.join(MODELS_DIR, "iscx_scaler.pkl"), "wb"))
pickle.dump(le,       open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "wb"))
print("  💾 Model saved to models/ — restart ryu-manager to use it.\n")
print(f"{SEP}\n  ✅ All done! Check the 4 PNG figures generated.\n{SEP}")
