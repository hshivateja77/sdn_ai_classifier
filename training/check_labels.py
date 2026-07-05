import pandas as pd
import os

DATASET_PATH = "../dataset/ISCX/csv"

all_labels = []

for file in os.listdir(DATASET_PATH):
    if file.endswith(".csv"):
        print(f"\n📂 Reading: {file}")

        df = pd.read_csv(os.path.join(DATASET_PATH, file))

        # normalize column names
        df.columns = df.columns.str.strip().str.lower()

        # find label column
        label_col = None
        for col in df.columns:
            if "class" in col or "label" in col:
                label_col = col
                break

        if label_col is None:
            print("❌ No label column found")
            continue

        labels = df[label_col].dropna().unique()

        print(f"✅ Labels in this file:")
        print(labels)

        all_labels.extend(labels)

# FINAL UNIQUE LABELS
print("\n🔥 FINAL UNIQUE LABELS IN DATASET:")
print(pd.Series(all_labels).dropna().unique())
