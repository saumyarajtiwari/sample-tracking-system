"""
api/app.py
----------
FastAPI backend for the Sample Tracking System.

Endpoints:
    GET  /health          — confirms API is live and models are loaded
    POST /predict-tat     — predicts actual TAT in hours for a given sample
    POST /detect-anomaly  — returns anomaly score and delay risk flag

Both models are loaded once at startup and reused for all requests.
No database is used — this is a stateless prediction service.

Author: Saumyaraj Tiwari
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import numpy as np
import joblib
import os

# ── Load models at startup ────────────────────────────────────────────────────
MODEL_DIR        = "models"
TAT_MODEL_PATH   = os.path.join(MODEL_DIR, "tat_predictor.joblib")
ANOM_MODEL_PATH  = os.path.join(MODEL_DIR, "anomaly_detector.joblib")
ENCODER_PATH     = os.path.join(MODEL_DIR, "label_encoders.joblib")

try:
    tat_model      = joblib.load(TAT_MODEL_PATH)
    anomaly_model  = joblib.load(ANOM_MODEL_PATH)
    encoders       = joblib.load(ENCODER_PATH)
    MODELS_LOADED  = True
except Exception as e:
    MODELS_LOADED  = False
    LOAD_ERROR     = str(e)

# ── Valid categories (must match training data exactly) ───────────────────────
VALID_TEST_TYPES = [
    "Carrier Screening",
    "Cytogenetics",
    "Gene Panel",
    "Pharmacogenomics",
    "Whole Exome Sequencing",
    "Whole Genome Sequencing",
]

VALID_PRIORITIES = ["Routine", "STAT", "Urgent"]

VALID_INSTRUMENTS = [
    "Cytovision-01",
    "DNBSEQ-E25-01",
    "DNBSEQ-G400-01",
    "DNBSEQ-G400-02",
    "DNBSEQ-T7-01",
    "QIAsymphony-01",
]

EXPECTED_TAT_MAP = {
    "Whole Exome Sequencing":  72,
    "Whole Genome Sequencing": 96,
    "Gene Panel":              48,
    "Cytogenetics":            120,
    "Carrier Screening":       48,
    "Pharmacogenomics":        36,
}

PRIORITY_MULTIPLIER = {
    "Routine": 1.00,
    "Urgent":  0.70,
    "STAT":    0.45,
}

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sample Tracking System — Prediction API",
    description=(
        "Provides TAT prediction and anomaly detection for biological samples "
        "moving through a genetics laboratory workflow. "
        "Part of the AI Laboratory Intelligence Platform."
    ),
    version="1.0.0",
)

# ── Request schema ────────────────────────────────────────────────────────────
class SampleRequest(BaseModel):
    test_type: str = Field(
        ...,
        description="Type of genetic test ordered",
        example="Whole Exome Sequencing",
    )
    priority: str = Field(
        ...,
        description="Sample priority level",
        example="Urgent",
    )
    instrument: str = Field(
        ...,
        description="Instrument assigned for analytical stage",
        example="DNBSEQ-G400-01",
    )
    pre_qc_fail: int = Field(
        ...,
        ge=0, le=1,
        description="1 if pre-analytical QC failed, 0 otherwise",
        example=0,
    )
    analytical_fail: int = Field(
        ...,
        ge=0, le=1,
        description="1 if analytical stage failed and rerun was needed, 0 otherwise",
        example=0,
    )
    delay_event: int = Field(
        ...,
        ge=0, le=1,
        description="1 if an external delay event occurred, 0 otherwise",
        example=0,
    )
    received_on_weekend: int = Field(
        ...,
        ge=0, le=1,
        description="1 if sample was received on a weekend, 0 otherwise",
        example=0,
    )
    stage1_duration_hours: float = Field(..., gt=0, description="Reception stage duration in hours", example=0.5)
    stage2_duration_hours: float = Field(..., gt=0, description="Pre-analytical stage duration in hours", example=8.0)
    stage3_duration_hours: float = Field(..., gt=0, description="Analytical stage duration in hours", example=24.0)
    stage4_duration_hours: float = Field(..., gt=0, description="Post-analytical stage duration in hours", example=12.0)
    stage5_duration_hours: float = Field(..., gt=0, description="Report dispatch stage duration in hours", example=1.0)


# ── Helper: encode and build feature vector ───────────────────────────────────
def build_feature_vector(req: SampleRequest) -> np.ndarray:
    """
    Encodes a SampleRequest into the numeric feature vector
    expected by both ML models. Order must match FEATURE_COLS in train_model.py.
    """
    expected_tat = (
        EXPECTED_TAT_MAP[req.test_type] * PRIORITY_MULTIPLIER[req.priority]
    )

    test_type_enc  = encoders["test_type"].transform([req.test_type])[0]
    priority_enc   = encoders["priority"].transform([req.priority])[0]
    instrument_enc = encoders["instrument"].transform([req.instrument])[0]

    features = np.array([[
        test_type_enc,
        priority_enc,
        instrument_enc,
        expected_tat,
        req.pre_qc_fail,
        req.analytical_fail,
        req.delay_event,
        req.received_on_weekend,
        req.stage1_duration_hours,
        req.stage2_duration_hours,
        req.stage3_duration_hours,
        req.stage4_duration_hours,
        req.stage5_duration_hours,
    ]])

    return features, expected_tat


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """Returns API status and model load confirmation."""
    if not MODELS_LOADED:
        raise HTTPException(
            status_code=503,
            detail=f"Models failed to load: {LOAD_ERROR}"
        )
    return {
        "status":        "operational",
        "models_loaded": True,
        "tat_model":     "tat_predictor.joblib",
        "anomaly_model": "anomaly_detector.joblib",
        "api_version":   "1.0.0",
    }


@app.post("/predict-tat")
def predict_tat(req: SampleRequest):
    """
    Predicts the actual turnaround time (TAT) for a sample in hours.
    Also returns whether the sample is predicted to breach its deadline.
    """
    if not MODELS_LOADED:
        raise HTTPException(status_code=503, detail="Models not loaded.")

    # Validate inputs
    if req.test_type not in VALID_TEST_TYPES:
        raise HTTPException(status_code=422, detail=f"Invalid test_type. Valid options: {VALID_TEST_TYPES}")
    if req.priority not in VALID_PRIORITIES:
        raise HTTPException(status_code=422, detail=f"Invalid priority. Valid options: {VALID_PRIORITIES}")
    if req.instrument not in VALID_INSTRUMENTS:
        raise HTTPException(status_code=422, detail=f"Invalid instrument. Valid options: {VALID_INSTRUMENTS}")

    features, expected_tat = build_feature_vector(req)
    predicted_tat = float(tat_model.predict(features)[0])
    predicted_tat = round(max(1.0, predicted_tat), 2)

    breach_predicted = predicted_tat > expected_tat
    breach_margin    = round(predicted_tat - expected_tat, 2)

    if breach_predicted:
        if breach_margin > 24:
            risk_level = "HIGH"
        elif breach_margin > 8:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
    else:
        risk_level = "NONE"

    return {
        "predicted_tat_hours": predicted_tat,
        "expected_tat_hours":  round(expected_tat, 2),
        "breach_predicted":    breach_predicted,
        "breach_margin_hours": max(0.0, breach_margin),
        "risk_level":          risk_level,
        "interpretation": (
            f"Sample predicted to complete in {predicted_tat:.1f} hours. "
            f"Expected TAT is {expected_tat:.1f} hours. "
            + (f"Predicted breach by {breach_margin:.1f} hours — risk level: {risk_level}."
               if breach_predicted else "Sample is predicted to meet its deadline.")
        ),
    }


@app.post("/detect-anomaly")
def detect_anomaly(req: SampleRequest):
    """
    Runs the Isolation Forest anomaly detector on the sample.
    Returns anomaly score and a delay risk flag.
    Negative scores closer to -0.13 indicate high anomaly probability.
    """
    if not MODELS_LOADED:
        raise HTTPException(status_code=503, detail="Models not loaded.")

    if req.test_type not in VALID_TEST_TYPES:
        raise HTTPException(status_code=422, detail=f"Invalid test_type. Valid options: {VALID_TEST_TYPES}")
    if req.priority not in VALID_PRIORITIES:
        raise HTTPException(status_code=422, detail=f"Invalid priority. Valid options: {VALID_PRIORITIES}")
    if req.instrument not in VALID_INSTRUMENTS:
        raise HTTPException(status_code=422, detail=f"Invalid instrument. Valid options: {VALID_INSTRUMENTS}")

    features, _ = build_feature_vector(req)

    anomaly_label = int(anomaly_model.predict(features)[0])   # -1 = anomaly, 1 = normal
    anomaly_score = float(anomaly_model.decision_function(features)[0])
    anomaly_score = round(anomaly_score, 6)

    is_anomaly = anomaly_label == -1

    # Normalise score to 0-100 risk scale for readability
    # Score range from training: approx -0.1336 to 0.1556
    score_min, score_max = -0.1336, 0.1556
    normalised = 1 - (anomaly_score - score_min) / (score_max - score_min)
    risk_percent = round(min(100, max(0, normalised * 100)), 1)

    return {
        "is_anomaly":      is_anomaly,
        "anomaly_score":   anomaly_score,
        "risk_percent":    risk_percent,
        "anomaly_label":   anomaly_label,
        "interpretation": (
            f"Delay risk score: {risk_percent}%. "
            + ("Sample flagged as anomalous — elevated risk of TAT breach or processing issue."
               if is_anomaly else "Sample within normal processing parameters.")
        ),
    }


@app.get("/valid-inputs")
def valid_inputs():
    """Returns all valid input values for dropdowns and validation."""
    return {
        "test_types":  VALID_TEST_TYPES,
        "priorities":  VALID_PRIORITIES,
        "instruments": VALID_INSTRUMENTS,
    }
