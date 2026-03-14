# Project 2 — Sample Tracking System
## Learning Notes — Saumyaraj Tiwari

---

## What I Built

An AI-powered sample tracking system for a genetics laboratory. The system tracks biological samples through five workflow stages — reception, pre-analytical, analytical, post-analytical, and report dispatch — and uses machine learning to predict turnaround time and flag samples at risk of missing their deadline.

---

## Why I Built This

In my work as an NGS laboratory professional, TAT breaches are one of the most common operational problems. Samples get delayed at extraction, instruments go down, batches get held over weekends. By the time a delay is visible, it is often too late to intervene. This system is designed to predict that delay before it happens.

---

## What Each File Does

- **src/generate_data.py** — creates 800 synthetic sample journeys with realistic TAT patterns, QC failure rates, and delay events. Designed so real lab data can replace this later.
- **src/train_model.py** — trains two models: an XGBoost regressor for TAT prediction and an Isolation Forest for anomaly detection.
- **api/app.py** — FastAPI backend that serves predictions via HTTP. Three endpoints: health check, TAT prediction, anomaly detection.
- **dashboard/app.py** — Streamlit dashboard with a clinical design. Input form at the top, results below, compliance chart at the bottom.

---

## What I Learned

### Machine Learning
- XGBoost regression works differently from classification — the output is a continuous number (hours), not a category
- Isolation Forest is unsupervised — it does not need labeled delay data to find anomalous samples. It learns what normal looks like and flags deviations.
- Feature importance shows that the analytical stage duration is the strongest predictor of TAT after the expected TAT itself — which matches real lab experience

### Software
- FastAPI uses Pydantic models to validate incoming data before it reaches the ML model — this prevents bad inputs from crashing the prediction
- Streamlit reruns the entire script every time a user interacts with the page — this is why we use st.cache_data to avoid reloading the dataset on every click
- CSS inside Streamlit requires unsafe_allow_html=True and careful selector targeting because Streamlit wraps everything in its own div structure

### Lab Knowledge Applied
- Weekend hold logic — most genetics labs do not run samples over weekends, so TAT calculations must account for this dead time
- QC failure at pre-analytical stage causes a repeat extraction, which adds significant time — modeled this explicitly
- Instrument failure rates differ by platform — DNBSEQ-G400 has a higher failure rate than DNBSEQ-T7 in our simulation, reflecting real-world variation

---

## Model Performance

| Model | Metric | Value |
|-------|--------|-------|
| TAT Predictor | MAE | 21.58 hours |
| TAT Predictor | R-squared | 0.61 |
| Anomaly Detector | Flag rate in delayed samples | 39.9% |
| Anomaly Detector | Flag rate in on-time samples | 8.4% |

---

## What I Would Improve With Real Data

- Retrain models on actual sample journey data from our LIMS
- Add operator-level features — some operators are faster than others
- Include reagent lot numbers as a feature — certain lots have higher failure rates
- Build a real-time alert system that sends notifications when a sample crosses a risk threshold

---

## Date Started
January 2025

## Date Completed
March 2025
