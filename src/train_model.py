"""
train_model.py
--------------
Trains two machine learning models on synthetic sample journey data.

Model 1 — TAT Predictor (XGBoost Regressor)
    Input  : test type, priority, instrument, QC flags, stage durations
    Output : predicted actual TAT in hours

Model 2 — Delay Risk Detector (Isolation Forest)
    Input  : same feature set
    Output : anomaly score — high score = sample is at risk of delay

Both models are saved to models/ as .joblib files for use by the API
and dashboard without retraining.

Author: Saumyaraj Tiwari
"""

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from xgboost import XGBRegressor

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH        = "data/synthetic/sample_journeys.csv"
MODEL_DIR        = "models"
TAT_MODEL_PATH   = os.path.join(MODEL_DIR, "tat_predictor.joblib")
ANOM_MODEL_PATH  = os.path.join(MODEL_DIR, "anomaly_detector.joblib")
ENCODER_PATH     = os.path.join(MODEL_DIR, "label_encoders.joblib")

os.makedirs(MODEL_DIR, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"  Rows loaded: {len(df)}")

# ── Feature engineering ───────────────────────────────────────────────────────
# These are the features both models will use.
# Categorical columns are label-encoded (converted to integers).
# Stage durations give the models timing signals at each step.

CATEGORICAL_COLS = ["test_type", "priority", "instrument"]
FEATURE_COLS = [
    "test_type",
    "priority",
    "instrument",
    "expected_tat_hours",
    "pre_qc_fail",
    "analytical_fail",
    "delay_event",
    "received_on_weekend",
    "stage1_duration_hours",
    "stage2_duration_hours",
    "stage3_duration_hours",
    "stage4_duration_hours",
    "stage5_duration_hours",
]
TARGET_COL = "actual_tat_hours"

print("\nEncoding categorical features...")
encoders = {}
df_encoded = df.copy()

for col in CATEGORICAL_COLS:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col])
    encoders[col] = le
    print(f"  {col}: {list(le.classes_)}")

# Save encoders — the API needs these to encode incoming requests
joblib.dump(encoders, ENCODER_PATH)
print(f"\n  Encoders saved to {ENCODER_PATH}")

# ── Prepare matrices ──────────────────────────────────────────────────────────
X = df_encoded[FEATURE_COLS].values
y = df_encoded[TARGET_COL].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"\nTrain set : {len(X_train)} samples")
print(f"Test set  : {len(X_test)} samples")


# ── Model 1: TAT Predictor (XGBoost Regressor) ────────────────────────────────
print("\n" + "=" * 55)
print("  TRAINING MODEL 1 — TAT PREDICTOR (XGBoost)")
print("=" * 55)

tat_model = XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.80,
    colsample_bytree=0.80,
    random_state=42,
    verbosity=0,
)

tat_model.fit(X_train, y_train)

y_pred = tat_model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print(f"\n  Mean Absolute Error (MAE)  : {mae:.2f} hours")
print(f"  Root Mean Squared Error    : {rmse:.2f} hours")
print(f"  R-squared (R2)             : {r2:.4f}")

# Feature importance
importance_df = pd.DataFrame({
    "feature":    FEATURE_COLS,
    "importance": tat_model.feature_importances_,
}).sort_values("importance", ascending=False)

print("\n  Feature importances:")
for _, row in importance_df.iterrows():
    bar = "#" * int(row["importance"] * 60)
    print(f"    {row['feature']:<30} {bar}  {row['importance']:.4f}")

joblib.dump(tat_model, TAT_MODEL_PATH)
print(f"\n  Model saved to {TAT_MODEL_PATH}")


# ── Model 2: Delay Risk Detector (Isolation Forest) ───────────────────────────
print("\n" + "=" * 55)
print("  TRAINING MODEL 2 — DELAY RISK DETECTOR (Isolation Forest)")
print("=" * 55)

# Isolation Forest trains on all data — it is unsupervised.
# contamination=0.15 tells the model to treat ~15% of samples as anomalies,
# which aligns with our observed delay rate.

anomaly_model = IsolationForest(
    n_estimators=200,
    contamination=0.15,
    random_state=42,
)

anomaly_model.fit(X)

# Score all samples: lower (more negative) = more anomalous
scores = anomaly_model.decision_function(X)
labels = anomaly_model.predict(X)  # -1 = anomaly, 1 = normal

n_anomalies = (labels == -1).sum()
print(f"\n  Samples flagged as anomalous : {n_anomalies} ({n_anomalies/len(X)*100:.1f}%)")
print(f"  Anomaly score range         : {scores.min():.4f} to {scores.max():.4f}")

# Validate: check that flagged anomalies overlap with known delay events
df_check = df.copy()
df_check["anomaly_label"] = labels
df_check["anomaly_score"] = scores

delayed   = df_check[df_check["delay_event"] == 1]
on_time   = df_check[df_check["delay_event"] == 0]

delayed_flagged  = (delayed["anomaly_label"] == -1).mean() * 100
on_time_flagged  = (on_time["anomaly_label"] == -1).mean() * 100

print(f"\n  Anomaly flag rate among delayed samples  : {delayed_flagged:.1f}%")
print(f"  Anomaly flag rate among on-time samples  : {on_time_flagged:.1f}%")
print("  (Higher rate in delayed group confirms the model is detecting real signals)")

joblib.dump(anomaly_model, ANOM_MODEL_PATH)
print(f"\n  Model saved to {ANOM_MODEL_PATH}")


# ── Final summary ─────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  TRAINING COMPLETE")
print("=" * 55)
print(f"  TAT Predictor    -> {TAT_MODEL_PATH}")
print(f"  Anomaly Detector -> {ANOM_MODEL_PATH}")
print(f"  Label Encoders   -> {ENCODER_PATH}")
print("\n  Both models are ready for use by the API and dashboard.")
print("=" * 55)
