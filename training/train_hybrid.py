import os
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                               GradientBoostingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


class StringLabelModel:
    """Wraps a model trained on numeric labels so predict() returns original strings."""
    def __init__(self, model, label_encoder):
        self.model = model
        self.le = label_encoder

    def predict(self, X):
        return self.le.inverse_transform(self.model.predict(X))

    def predict_proba(self, X):
        return self.model.predict_proba(X)

# ─────────────────────────────────────────────────────────────────────────────
# FEATURES (must match the controller's decision_engine.py attack_cols)
# ─────────────────────────────────────────────────────────────────────────────
FEATURES = [
    "duration", "packet_count", "byte_count",
    "packet_rate", "byte_rate", "avg_packet_size"
]


def load_dataset():
    data_path = "../dataset/CICIDS2017/"
    all_files = [f for f in os.listdir(data_path) if f.endswith(".csv")]
    df_list   = []
    for file in all_files:
        file_path = os.path.join(data_path, file)
        print(f"📂 Loading {file}...")
        try:
            df_list.append(pd.read_csv(file_path))
        except Exception as e:
            print(f"⚠️  Skipping {file}: {e}")
    df = pd.concat(df_list, ignore_index=True)
    print(f"✅ All files loaded — {len(df):,} rows\n")
    return df


def preprocess(df):
    print("⚙️  Preprocessing data...")
    df.columns = df.columns.str.strip().str.lower()

    # Feature engineering — must match evaluate_accuracy.py and controller
    df["duration"]        = df["flow duration"]
    df["packet_count"]    = df["total fwd packets"] + df["total backward packets"]
    df["byte_count"]      = df["total length of fwd packets"]
    df["packet_rate"]     = df["flow packets/s"]
    df["byte_rate"]       = df["flow bytes/s"]
    df["avg_packet_size"] = df["average packet size"]

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df.sample(n=min(100000, len(df)), random_state=42)

    print(f"✅ Preprocessing complete — {len(df):,} samples\n")
    return df


def train():
    df = load_dataset()
    df = preprocess(df)

    X = df[FEATURES]
    y_str = df["label"].apply(lambda x: "Attack" if x != "BENIGN" else "Normal")

    print("Label distribution:")
    print(y_str.value_counts(), "\n")

    # Encode string labels to numeric (required by XGBoost/LightGBM)
    le = LabelEncoder()
    y = le.fit_transform(y_str)
    print(f"Label mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}\n")

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # ─────────────────────────────────────────────────────────────────────────
    # MODEL ZOO — 8 different algorithms to compare
    # ─────────────────────────────────────────────────────────────────────────
    models = {
        "RandomForest":       RandomForestClassifier(
                                  n_estimators=200, max_depth=25,
                                  n_jobs=-1, random_state=42),

        "ExtraTrees":         ExtraTreesClassifier(
                                  n_estimators=200, max_depth=25,
                                  n_jobs=-1, random_state=42),

        "GradientBoosting":   GradientBoostingClassifier(
                                  n_estimators=150, learning_rate=0.05,
                                  max_depth=8, random_state=42),

        "XGBoost":            XGBClassifier(
                                  n_estimators=200, learning_rate=0.05,
                                  max_depth=8, subsample=0.8,
                                  use_label_encoder=False,
                                  eval_metric="logloss",
                                  n_jobs=-1, random_state=42),

        "LightGBM":           LGBMClassifier(
                                  n_estimators=200, learning_rate=0.05,
                                  max_depth=8, n_jobs=-1, random_state=42),

        "KNN":                KNeighborsClassifier(n_neighbors=7, n_jobs=-1),

        "LogisticRegression": LogisticRegression(
                                  max_iter=500, n_jobs=-1, random_state=42),

        "SVM":                SVC(kernel="rbf", probability=True,
                                  cache_size=1000, random_state=42),
    }

    results    = {}
    best_acc   = 0.0
    best_name  = ""
    best_model = None

    print("=" * 60)
    print("  TRAINING & COMPARING ALL MODELS")
    print("=" * 60)

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)
        results[name] = acc
        print(f"   [OK] {name} Accuracy: {acc * 100:.4f}%")
        print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4))

        if acc > best_acc:
            best_acc   = acc
            best_name  = name
            best_model = model

    # ─────────────────────────────────────────────────────────────────────────
    # SOFT VOTING ENSEMBLE (combines top 5 probability-aware models)
    # ─────────────────────────────────────────────────────────────────────────
    print("\nTraining Soft Voting Ensemble (RF + ET + XGB + LGB + GBT)...")

    voting = VotingClassifier(
        estimators=[
            ("rf",  models["RandomForest"]),
            ("et",  models["ExtraTrees"]),
            ("xgb", models["XGBoost"]),
            ("lgb", models["LightGBM"]),
            ("gbt", models["GradientBoosting"]),
        ],
        voting="soft",
        n_jobs=-1,
    )
    voting.fit(X_train, y_train)
    vote_pred = voting.predict(X_test)
    vote_acc  = accuracy_score(y_test, vote_pred)
    results["VotingEnsemble"] = vote_acc
    print(f"   [OK] VotingEnsemble Accuracy: {vote_acc * 100:.4f}%")
    print(classification_report(y_test, vote_pred, target_names=le.classes_, digits=4))

    if vote_acc > best_acc:
        best_acc   = vote_acc
        best_name  = "VotingEnsemble"
        best_model = voting

    # ─────────────────────────────────────────────────────────────────────────
    # FINAL LEADERBOARD
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  MODEL LEADERBOARD (sorted by accuracy)")
    print("=" * 60)
    for name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
        marker = " <-- BEST" if name == best_name else ""
        print(f"  {name:<22} {acc * 100:.4f}%{marker}")
    print("=" * 60)
    print(f"\n  Winner: {best_name} with {best_acc * 100:.4f}% accuracy\n")

    # ─────────────────────────────────────────────────────────────────────────
    # SAVE BEST MODEL (wrapped so predict() returns string labels)
    # ─────────────────────────────────────────────────────────────────────────
    os.makedirs("../models", exist_ok=True)
    wrapped_model = StringLabelModel(best_model, le)
    pickle.dump(wrapped_model, open("../models/hybrid_model.pkl", "wb"))
    pickle.dump(scaler,        open("../models/hybrid_scaler.pkl", "wb"))
    print(f"  [OK] Best model ({best_name}) saved to models/hybrid_model.pkl")


if __name__ == "__main__":
    train()
