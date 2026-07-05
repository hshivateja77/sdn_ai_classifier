import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv("dataset.csv")

# Features MUST match Ryu
features = [
    'flow_duration',
    'total_packets',
    'total_bytes',
    'bytes_per_second',
    'avg_packet_size',
    'protocol'
]

X = df[features]
y = df['label']

# Train model
model = RandomForestClassifier(n_estimators=200)
model.fit(X, y)

print("✅ Model trained successfully")

# Save model
joblib.dump(model, "model.pkl")
