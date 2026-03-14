# Sample Tracking System

An AI-powered sample lifecycle management system for genetic testing laboratories. Tracks biological samples from reception to report dispatch, predicts turnaround time (TAT) using machine learning, and flags samples at risk of breaching their deadline before the breach occurs.

Part of the **AI Laboratory Intelligence Platform** — a three-project suite of production-ready AI tools built for clinical genomics workflows.

---

## The Problem

In a high-throughput genetics laboratory, samples move through multiple stages — accessioning, extraction, QC, sequencing, bioinformatics review, and report generation. Each stage introduces variability. A QC failure at pre-analytical stage, an instrument downtime event, or a reagent shortage can cascade into a significant TAT breach.

Most laboratories track samples reactively — they discover a breach after it has already occurred. This system shifts that to a predictive model: given what is known about a sample at any point in its journey, how likely is it to miss its deadline, and by how much?

---

## What This System Does

- Registers samples with full metadata: test type, priority level, assigned instrument, operator ID
- Tracks each sample through five workflow stages with timestamps and QC status at every stage
- Predicts actual TAT in hours using an XGBoost regression model
- Detects anomalous samples — those deviating from normal processing patterns — using Isolation Forest
- Scores delay risk on a 0–100 scale for clear triage
- Logs an immutable chain of custody audit trail for every sample movement
- Flags STAT and urgent samples for elevated priority handling
- Presents all outputs through a clinical-grade Streamlit dashboard

---

## Workflow Stages Tracked

| Stage | Name | Description |
|-------|------|-------------|
| 1 | Reception | Sample arrives, barcode logged, accessioning complete |
| 2 | Pre-analytical | DNA/RNA extraction, quantification, QC pass/fail |
| 3 | Analytical | Instrument run — sequencing or cytogenetic analysis |
| 4 | Post-analytical | Bioinformatics pipeline, variant calling, clinical review |
| 5 | Report Dispatch | Final report generated and dispatched to clinician |

---

## Machine Learning Models

### Model 1 — TAT Predictor (XGBoost Regressor)

Predicts the actual turnaround time in hours for a given sample based on its test type, priority, instrument assignment, QC outcomes, and stage durations.

| Metric | Value |
|--------|-------|
| Mean Absolute Error | 21.58 hours |
| Root Mean Squared Error | 26.36 hours |
| R-squared | 0.61 |
| Training samples | 640 |
| Test samples | 160 |

Top predictive features: expected TAT, analytical stage duration, post-analytical stage duration.

### Model 2 — Delay Risk Detector (Isolation Forest)

Unsupervised anomaly detection model that learns the distribution of normal sample journeys and flags deviations. No labeled delay data required — the model identifies outliers from the feature space directly.

| Metric | Value |
|--------|-------|
| Contamination parameter | 15% |
| Anomaly flag rate in delayed samples | 39.9% |
| Anomaly flag rate in on-time samples | 8.4% |
| Signal ratio | 4.7x higher in delayed group |

---

## Folder Structure
```
sample-tracking-system/
├── data/
│   ├── synthetic/          # Generated sample journey data (800 samples)
│   └── real/               # Drop real lab data here — no code changes needed
├── models/
│   ├── tat_predictor.joblib
│   ├── anomaly_detector.joblib
│   └── label_encoders.joblib
├── src/
│   ├── generate_data.py    # Synthetic data generation
│   └── train_model.py      # Model training pipeline
├── api/
│   └── app.py              # FastAPI prediction backend
├── dashboard/
│   └── app.py              # Streamlit clinical dashboard
├── notes/                  # Learning notes and project diary
├── .streamlit/
│   └── config.toml         # Streamlit theme configuration
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## How to Run

### Option 1 — Run locally
```bash
# Clone the repository
git clone https://github.com/saumyarajtiwari/sample-tracking-system.git
cd sample-tracking-system

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Generate synthetic data
python src/generate_data.py

# Train models
python src/train_model.py

# Start the API (Terminal 1)
uvicorn api.app:app --reload --port 8001

# Start the dashboard (Terminal 2)
streamlit run dashboard/app.py --server.port 8502
```

Open `http://localhost:8502` in your browser.

### Option 2 — Run with Docker
```bash
docker-compose up --build
```

API will be available at `http://localhost:8001`.

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Confirms API is live and models are loaded |
| POST | /predict-tat | Returns predicted TAT and breach risk |
| POST | /detect-anomaly | Returns anomaly score and delay risk flag |
| GET | /valid-inputs | Returns all valid input values |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Data generation | Python, NumPy, pandas |
| Machine learning | XGBoost, scikit-learn (Isolation Forest) |
| API backend | FastAPI, Uvicorn, Pydantic |
| Dashboard | Streamlit, Matplotlib |
| Containerisation | Docker, Docker Compose |
| Deployment | Streamlit Cloud, Docker Hub |

---

## Data Design

The system is built to work with synthetic data out of the box and accept real laboratory data without any code changes. To use real data:

1. Place your sample journey CSV in `data/real/`
2. Ensure column names match the schema in `data/synthetic/sample_journeys.csv`
3. Update the data path in `src/train_model.py`
4. Retrain the models with `python src/train_model.py`

The synthetic dataset simulates 800 sample journeys across six genetic test types with realistic TAT distributions, QC failure rates, instrument downtime events, and weekend batch hold patterns.

---

## Roadmap

- [ ] Connect to a live LIMS database for real-time sample ingestion
- [ ] Add SMS/email alert triggers for high-risk samples
- [ ] Extend anomaly model with labeled delay data as it accumulates
- [ ] Build operator performance analytics module
- [ ] Add support for MGI DNBSEQ platform run metadata as direct input

---

## AI Laboratory Intelligence Platform

This project is Part 2 of a three-project platform:

| Project | Repository | Description |
|---------|-----------|-------------|
| 1 | [NGS Run Failure Predictor](https://github.com/saumyarajtiwari/ngs-run-failure-predictor) | Predicts sequencing run failure before a run completes |
| 2 | Sample Tracking System | Tracks samples and predicts TAT breach risk |
| 3 | Lab Workflow Optimizer | Optimises instrument utilisation and batch scheduling |

---

## Author

**Saumyaraj Tiwari**
Genetics and Genomics Laboratory Professional — NGS Specialist (MGI Platform)
[GitHub](https://github.com/saumyarajtiwari) | [LinkedIn](https://www.linkedin.com/in/saumyarajtiwari)
