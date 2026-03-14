"""
dashboard/app.py
----------------
Streamlit clinical dashboard for the Sample Tracking System.

Layout:
    Top panel  — sample input form in a clean grid
    Results    — TAT prediction, anomaly risk, stage breakdown
    Bottom     — dataset compliance overview and chart

Calls the FastAPI backend running on port 8001.

Design rules:
    - White background, dark navy input panel (#0a1628)
    - IBM Plex Sans for all text, IBM Plex Mono for numbers
    - No emojis anywhere
    - Clinical medical software aesthetic

Author: Saumyaraj Tiwari
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sample Tracking System",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'IBM Plex Sans', sans-serif !important;
    background-color: #ffffff !important;
}

/* Input panel */
.input-panel {
    background-color: #0a1628;
    padding: 1.4rem 1.8rem;
    margin-bottom: 1.5rem;
}
.input-panel-title {
    font-size: 1.25rem;
    font-weight: 600;
    color: #e8eef5;
    font-family: 'IBM Plex Sans', sans-serif;
    letter-spacing: -0.01em;
    margin-bottom: 0.2rem;
}
.input-panel-sub {
    font-size: 0.78rem;
    color: #4a6a8a;
    margin-bottom: 1.2rem;
    font-family: 'IBM Plex Sans', sans-serif;
}
.input-section-label {
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #3a5a7a;
    border-bottom: 1px solid #1a3050;
    padding-bottom: 0.3rem;
    margin-bottom: 0.7rem;
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Metric card */
.metric-card {
    background-color: #f4f7fb;
    border: 1px solid #dde4ee;
    border-left: 4px solid #1a3a5c;
    padding: 1.0rem 1.3rem;
    margin-bottom: 0.8rem;
}
.metric-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #6b7f96;
    margin-bottom: 0.25rem;
    font-family: 'IBM Plex Sans', sans-serif;
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 600;
    color: #0a1628;
    font-family: 'IBM Plex Mono', monospace;
    line-height: 1.1;
}
.metric-sub {
    font-size: 0.74rem;
    color: #8fa3bc;
    margin-top: 0.2rem;
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Badge */
.badge {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    font-size: 0.71rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    font-family: 'IBM Plex Mono', monospace;
    border: 1px solid;
    margin-bottom: 0.6rem;
}
.badge-high    { color: #7d1a1a; background: #fdf0f0; border-color: #c94040; }
.badge-medium  { color: #6b4a00; background: #fdf8ec; border-color: #c98a00; }
.badge-low     { color: #1a4d2e; background: #f0f7f3; border-color: #2e7d4f; }
.badge-none    { color: #1a3a5c; background: #f0f4fa; border-color: #3a6ea8; }
.badge-anomaly { color: #7d1a1a; background: #fdf0f0; border-color: #c94040; }
.badge-normal  { color: #1a4d2e; background: #f0f7f3; border-color: #2e7d4f; }

/* Section header */
.section-header {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.10em;
    color: #6b7f96;
    border-bottom: 1px solid #dde4ee;
    padding-bottom: 0.35rem;
    margin-bottom: 0.9rem;
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Interpretation box */
.interpretation {
    background: #f4f7fb;
    border: 1px solid #dde4ee;
    padding: 0.8rem 1.0rem;
    font-size: 0.84rem;
    color: #2c3e50;
    line-height: 1.65;
    font-family: 'IBM Plex Sans', sans-serif;
    margin-top: 0.5rem;
}

/* Hide Streamlit chrome */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }

/* Force selectbox and inputs readable */
.stSelectbox > div > div {
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.85rem !important;
}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
API_BASE = "http://127.0.0.1:8001"

TEST_TYPES = [
    "Carrier Screening", "Cytogenetics", "Gene Panel",
    "Pharmacogenomics", "Whole Exome Sequencing", "Whole Genome Sequencing",
]
PRIORITIES  = ["Routine", "Urgent", "STAT"]
INSTRUMENTS = [
    "Cytovision-01", "DNBSEQ-E25-01", "DNBSEQ-G400-01",
    "DNBSEQ-G400-02", "DNBSEQ-T7-01", "QIAsymphony-01",
]

NAVY  = "#0a1628"
STEEL = "#1a3a5c"
MUTED = "#6b7f96"
RED   = "#c94040"
AMBER = "#c98a00"
GREEN = "#2e7d4f"


# ── Load dataset ──────────────────────────────────────────────────────────────
@st.cache_data
def load_dataset():
    try:
        return pd.read_csv("data/synthetic/sample_journeys.csv")
    except FileNotFoundError:
        return None


# ── Input panel (top, full width, dark navy) ──────────────────────────────────
st.markdown("""
<div class='input-panel'>
    <div class='input-panel-title'>Sample Tracking System</div>
    <div class='input-panel-sub'>AI Laboratory Intelligence Platform — Turnaround Time Predictor</div>
</div>
""", unsafe_allow_html=True)

# Input rows
row1_col1, row1_col2, row1_col3 = st.columns(3)
with row1_col1:
    test_type = st.selectbox("Test Type", TEST_TYPES, index=4)
with row1_col2:
    priority = st.selectbox("Priority Level", PRIORITIES, index=0)
with row1_col3:
    instrument = st.selectbox("Assigned Instrument", INSTRUMENTS, index=2)

row2_col1, row2_col2, row2_col3, row2_col4 = st.columns(4)
with row2_col1:
    pre_qc_fail = st.selectbox("Pre-analytical QC", ["Pass", "Fail"])
with row2_col2:
    analytical_fail = st.selectbox("Analytical Stage", ["Pass", "Fail"])
with row2_col3:
    delay_event = st.selectbox("External Delay Event", ["No", "Yes"])
with row2_col4:
    received_on_weekend = st.selectbox("Received on Weekend", ["No", "Yes"])

row3_col1, row3_col2, row3_col3, row3_col4, row3_col5, row3_col6 = st.columns(6)
with row3_col1:
    s1 = st.number_input("Reception (hrs)",       min_value=0.1,  max_value=10.0,  value=0.5,  step=0.1)
with row3_col2:
    s2 = st.number_input("Pre-analytical (hrs)",  min_value=0.5,  max_value=48.0,  value=8.0,  step=0.5)
with row3_col3:
    s3 = st.number_input("Analytical (hrs)",      min_value=1.0,  max_value=120.0, value=24.0, step=1.0)
with row3_col4:
    s4 = st.number_input("Post-analytical (hrs)", min_value=0.5,  max_value=48.0,  value=12.0, step=0.5)
with row3_col5:
    s5 = st.number_input("Report Dispatch (hrs)", min_value=0.1,  max_value=10.0,  value=1.0,  step=0.1)
with row3_col6:
    st.markdown("<div style='margin-top:1.85rem;'></div>", unsafe_allow_html=True)
    run_button = st.button("Run Prediction", use_container_width=True)

st.markdown(
    "<hr style='border:none; border-top:1px solid #dde4ee; margin:1rem 0 1.4rem 0;'>",
    unsafe_allow_html=True,
)

# ── Payload ───────────────────────────────────────────────────────────────────
payload = {
    "test_type":             test_type,
    "priority":              priority,
    "instrument":            instrument,
    "pre_qc_fail":           1 if pre_qc_fail == "Fail" else 0,
    "analytical_fail":       1 if analytical_fail == "Fail" else 0,
    "delay_event":           1 if delay_event == "Yes" else 0,
    "received_on_weekend":   1 if received_on_weekend == "Yes" else 0,
    "stage1_duration_hours": s1,
    "stage2_duration_hours": s2,
    "stage3_duration_hours": s3,
    "stage4_duration_hours": s4,
    "stage5_duration_hours": s5,
}

# ── Prediction results ────────────────────────────────────────────────────────
if run_button:
    col_tat, col_anom = st.columns(2)

    with col_tat:
        st.markdown(
            "<div class='section-header'>TAT Prediction</div>",
            unsafe_allow_html=True,
        )
        try:
            r   = requests.post(f"{API_BASE}/predict-tat", json=payload, timeout=5)
            tat = r.json()

            predicted = tat["predicted_tat_hours"]
            expected  = tat["expected_tat_hours"]
            breach    = tat["breach_predicted"]
            margin    = tat["breach_margin_hours"]
            risk      = tat["risk_level"]

            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-label'>Predicted TAT</div>"
                f"<div class='metric-value'>{predicted:.1f} hrs</div>"
                f"<div class='metric-sub'>Expected: {expected:.1f} hrs</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            badge_class = {
                "HIGH": "badge-high", "MEDIUM": "badge-medium",
                "LOW":  "badge-low",  "NONE":   "badge-none",
            }.get(risk, "badge-none")

            st.markdown(
                f"<span class='badge {badge_class}'>RISK: {risk}</span>",
                unsafe_allow_html=True,
            )

            if breach:
                st.markdown(
                    f"<div class='metric-card'>"
                    f"<div class='metric-label'>Projected Breach</div>"
                    f"<div class='metric-value' style='font-size:1.4rem;color:#c94040;'>"
                    f"+{margin:.1f} hrs</div>"
                    f"<div class='metric-sub'>beyond deadline</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div class='metric-card'>"
                    f"<div class='metric-label'>Deadline Status</div>"
                    f"<div class='metric-value' style='font-size:1.2rem;color:#2e7d4f;'>"
                    f"Within TAT</div>"
                    f"<div class='metric-sub'>no breach predicted</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"<div class='interpretation'>{tat['interpretation']}</div>",
                unsafe_allow_html=True,
            )

        except Exception as e:
            st.error(f"TAT prediction failed: {e}")

    with col_anom:
        st.markdown(
            "<div class='section-header'>Delay Risk Detection</div>",
            unsafe_allow_html=True,
        )
        try:
            r2   = requests.post(f"{API_BASE}/detect-anomaly", json=payload, timeout=5)
            anom = r2.json()

            is_anom    = anom["is_anomaly"]
            risk_pct   = anom["risk_percent"]
            anom_score = anom["anomaly_score"]

            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-label'>Delay Risk Score</div>"
                f"<div class='metric-value'>{risk_pct:.1f}%</div>"
                f"<div class='metric-sub'>Isolation Forest score: {anom_score:.4f}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            badge_anom = "badge-anomaly" if is_anom else "badge-normal"
            label_anom = "ANOMALOUS" if is_anom else "NORMAL"
            st.markdown(
                f"<span class='badge {badge_anom}'>STATUS: {label_anom}</span>",
                unsafe_allow_html=True,
            )

            # Risk gauge bar
            fig, ax = plt.subplots(figsize=(5, 0.55))
            fig.patch.set_facecolor("#f4f7fb")
            ax.set_facecolor("#f4f7fb")
            ax.barh(0, 100, color="#dde4ee", height=0.5)
            bar_color = RED if risk_pct > 70 else (AMBER if risk_pct > 40 else GREEN)
            ax.barh(0, risk_pct, color=bar_color, height=0.5)
            ax.set_xlim(0, 100)
            ax.set_ylim(-0.5, 0.5)
            ax.axis("off")
            ax.text(
                risk_pct / 2, 0, f"{risk_pct:.0f}%",
                ha="center", va="center",
                fontsize=7.5, color="white",
                fontfamily="monospace", fontweight="bold",
            )
            plt.tight_layout(pad=0)
            st.pyplot(fig, use_container_width=True)
            plt.close()

            st.markdown(
                f"<div class='interpretation'>{anom['interpretation']}</div>",
                unsafe_allow_html=True,
            )

        except Exception as e:
            st.error(f"Anomaly detection failed: {e}")

    # Stage breakdown
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-header'>Stage Duration Breakdown</div>",
        unsafe_allow_html=True,
    )
    stage_df = pd.DataFrame({
        "Stage": [
            "1 — Reception", "2 — Pre-analytical", "3 — Analytical",
            "4 — Post-analytical", "5 — Report Dispatch",
        ],
        "Duration (hrs)": [s1, s2, s3, s4, s5],
        "QC Status": [
            "PASS",
            "FAIL" if pre_qc_fail  == "Fail" else "PASS",
            "FAIL" if analytical_fail == "Fail" else "PASS",
            "PASS", "PASS",
        ],
    })
    stage_df["Proportion (%)"] = (
        stage_df["Duration (hrs)"] / stage_df["Duration (hrs)"].sum() * 100
    ).round(1)
    st.dataframe(stage_df, use_container_width=True, hide_index=True)


# ── Dataset compliance overview ───────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    "<div class='section-header'>Dataset TAT Compliance Overview</div>",
    unsafe_allow_html=True,
)

df = load_dataset()
if df is not None:
    c1, c2, c3, c4 = st.columns(4)
    tat_rate     = df["tat_met"].mean() * 100
    avg_tat      = df["actual_tat_hours"].mean()
    delay_rate   = df["delay_event"].mean() * 100
    qc_fail_rate = df["pre_qc_fail"].mean() * 100

    for col, label, value, sub in [
        (c1, "TAT Compliance Rate",    f"{tat_rate:.1f}%",    "samples completed on time"),
        (c2, "Average TAT",            f"{avg_tat:.1f} hrs",  "across all test types"),
        (c3, "Delay Event Rate",       f"{delay_rate:.1f}%",  "samples with external delays"),
        (c4, "Pre-analytical QC Fail", f"{qc_fail_rate:.1f}%","extraction failure rate"),
    ]:
        with col:
            st.markdown(
                f"<div class='metric-card'>"
                f"<div class='metric-label'>{label}</div>"
                f"<div class='metric-value'>{value}</div>"
                f"<div class='metric-sub'>{sub}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # Compliance chart
    st.markdown("<br>", unsafe_allow_html=True)
    compliance_by_type = (
        df.groupby("test_type")["tat_met"]
        .mean().mul(100).round(1).sort_values().reset_index()
    )
    compliance_by_type.columns = ["Test Type", "TAT Compliance (%)"]

    fig2, ax2 = plt.subplots(figsize=(9, 3.2))
    fig2.patch.set_facecolor("#ffffff")
    ax2.set_facecolor("#ffffff")

    bar_colors = [
        GREEN if v >= 50 else (AMBER if v >= 30 else RED)
        for v in compliance_by_type["TAT Compliance (%)"]
    ]
    bars = ax2.barh(
        compliance_by_type["Test Type"],
        compliance_by_type["TAT Compliance (%)"],
        color=bar_colors, height=0.5, edgecolor="none",
    )
    for bar, val in zip(bars, compliance_by_type["TAT Compliance (%)"]):
        ax2.text(
            val + 0.8, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center", ha="left",
            fontsize=8.5, color=NAVY, fontfamily="monospace",
        )

    ax2.set_xlabel("TAT Compliance (%)", fontsize=8.5, color=MUTED,
                   labelpad=8, fontfamily="sans-serif")
    ax2.set_xlim(0, 115)
    ax2.tick_params(axis="both", labelsize=8.5, colors=NAVY)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#dde4ee")
    ax2.spines["bottom"].set_color("#dde4ee")
    ax2.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.0f%%"))
    ax2.set_title(
        "TAT Compliance Rate by Test Type",
        fontsize=9, color=MUTED, pad=10,
        fontfamily="sans-serif", loc="left",
    )
    plt.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close()

else:
    st.info("Dataset not found. Run src/generate_data.py to generate sample data.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    "<hr style='border:none; border-top:1px solid #dde4ee; margin-top:2rem;'>"
    "<p style='font-size:0.70rem; color:#aab8c8; text-align:center; padding:0.4rem;'>"
    "Sample Tracking System — AI Laboratory Intelligence Platform — Saumyaraj Tiwari"
    "</p>",
    unsafe_allow_html=True,
)
