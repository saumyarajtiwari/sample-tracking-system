"""
generate_data.py
----------------
Generates synthetic sample journey data for the Sample Tracking System.
Simulates 800 biological samples moving through a 5-stage genetics lab workflow.

Stages:
    1. Reception
    2. Pre-analytical (extraction + QC)
    3. Analytical (instrument run)
    4. Post-analytical (review + variant calling)
    5. Report dispatch

Output:
    data/synthetic/sample_journeys.csv  — one row per sample, all features
    data/synthetic/stage_logs.csv       — one row per stage event (audit trail)

Author: Saumyaraj Tiwari
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import random

# ── Reproducibility ───────────────────────────────────────────────────────────
np.random.seed(42)
random.seed(42)

# ── Constants ─────────────────────────────────────────────────────────────────

N_SAMPLES = 800

TEST_TYPES = {
    "Whole Exome Sequencing": {"base_tat_hours": 72, "weight": 0.25},
    "Whole Genome Sequencing": {"base_tat_hours": 96, "weight": 0.15},
    "Gene Panel":              {"base_tat_hours": 48, "weight": 0.30},
    "Cytogenetics":            {"base_tat_hours": 120, "weight": 0.15},
    "Carrier Screening":       {"base_tat_hours": 48, "weight": 0.10},
    "Pharmacogenomics":        {"base_tat_hours": 36, "weight": 0.05},
}

PRIORITY_LEVELS = {
    "Routine": {"weight": 0.65, "tat_multiplier": 1.0},
    "Urgent":  {"weight": 0.25, "tat_multiplier": 0.70},
    "STAT":    {"weight": 0.10, "tat_multiplier": 0.45},
}

INSTRUMENTS = [
    "DNBSEQ-G400-01",
    "DNBSEQ-G400-02",
    "DNBSEQ-T7-01",
    "DNBSEQ-E25-01",
    "Cytovision-01",
    "QIAsymphony-01",
]

# Instruments with higher analytical failure rates
INSTRUMENT_FAILURE_RATE = {
    "DNBSEQ-G400-01": 0.05,
    "DNBSEQ-G400-02": 0.08,
    "DNBSEQ-T7-01":   0.04,
    "DNBSEQ-E25-01":  0.06,
    "Cytovision-01":  0.10,
    "QIAsymphony-01": 0.03,
}

OPERATORS = [f"OPR-{str(i).zfill(3)}" for i in range(1, 13)]  # OPR-001 to OPR-012

DELAY_REASONS = [
    "QC failure - repeat extraction",
    "Instrument downtime",
    "Reagent shortage",
    "Sample volume insufficient",
    "Weekend batch hold",
    "Operator unavailable",
    "Power interruption",
    "Software error - reanalysis",
    "Contamination detected",
]

# Simulation start window — samples arrive over a 60-day period
SIM_START = datetime(2024, 1, 1, 7, 0, 0)
SIM_END   = datetime(2024, 3, 1, 18, 0, 0)


# ── Helper functions ──────────────────────────────────────────────────────────

def random_arrival_time():
    """Return a random datetime within the simulation window, biased to weekday mornings."""
    delta_seconds = int((SIM_END - SIM_START).total_seconds())
    t = SIM_START + timedelta(seconds=random.randint(0, delta_seconds))
    # Bias toward working hours (07:00–18:00) — resample if outside
    for _ in range(5):
        if 7 <= t.hour <= 18:
            break
        t = SIM_START + timedelta(seconds=random.randint(0, delta_seconds))
    return t


def is_weekend(dt):
    """Return True if datetime falls on Saturday or Sunday."""
    return dt.weekday() >= 5


def stage_duration(base_hours, spread_fraction=0.25, is_stat=False, is_urgent=False):
    """
    Return a realistic duration for a stage in hours.
    Adds random variation and speeds up for priority samples.
    """
    spread = base_hours * spread_fraction
    duration = max(0.5, np.random.normal(loc=base_hours, scale=spread))
    if is_stat:
        duration *= 0.50
    elif is_urgent:
        duration *= 0.70
    return round(duration, 2)


def add_weekend_hold(dt, hours):
    """
    Advance a datetime by a given number of hours, but pause the clock
    over weekends (Saturday 18:00 to Monday 07:00).
    Simulates the reality that most labs do not run over weekends.
    """
    remaining = timedelta(hours=hours)
    current = dt
    while remaining.total_seconds() > 0:
        # Check if we're heading into a weekend
        if current.weekday() == 4 and current.hour >= 18:  # Friday evening
            # Jump to Monday 07:00
            days_to_monday = 3
            current = current.replace(hour=7, minute=0, second=0) + timedelta(days=days_to_monday)
        elif current.weekday() >= 5:  # Saturday or Sunday
            days_ahead = 7 - current.weekday()
            current = current.replace(hour=7, minute=0, second=0) + timedelta(days=days_ahead)
        else:
            current += remaining
            remaining = timedelta(0)
    return current


# ── Core simulation ───────────────────────────────────────────────────────────

def simulate_sample(sample_index):
    """
    Simulate the full journey of one sample through the lab.
    Returns a dict of summary features and a list of stage log rows.
    """

    # ── Identity ──────────────────────────────────────────────────────────────
    sample_id   = f"SMP-{str(sample_index).zfill(5)}"
    patient_id  = f"PAT-{str(random.randint(1, 5000)).zfill(5)}"

    test_type   = random.choices(
        list(TEST_TYPES.keys()),
        weights=[v["weight"] for v in TEST_TYPES.values()]
    )[0]

    priority    = random.choices(
        list(PRIORITY_LEVELS.keys()),
        weights=[v["weight"] for v in PRIORITY_LEVELS.values()]
    )[0]

    instrument  = random.choice(INSTRUMENTS)
    operator_id = random.choice(OPERATORS)

    is_stat   = priority == "STAT"
    is_urgent = priority == "Urgent"

    base_tat  = TEST_TYPES[test_type]["base_tat_hours"]
    tat_multiplier = PRIORITY_LEVELS[priority]["tat_multiplier"]
    expected_tat_hours = round(base_tat * tat_multiplier, 1)

    # ── Arrival ───────────────────────────────────────────────────────────────
    received_at = random_arrival_time()
    deadline    = received_at + timedelta(hours=expected_tat_hours)

    # ── Stage durations (hours) ───────────────────────────────────────────────
    # Stage 1: Reception (logging, accessioning)
    s1_duration = stage_duration(0.5, 0.3, is_stat, is_urgent)

    # Stage 2: Pre-analytical (extraction + QC)
    s2_base = base_tat * 0.20
    s2_duration = stage_duration(s2_base, 0.25, is_stat, is_urgent)

    # QC failure at pre-analytical stage — causes a repeat and adds delay
    pre_qc_fail = random.random() < 0.12  # 12% failure rate
    if pre_qc_fail:
        s2_duration += stage_duration(s2_base * 0.80, 0.2)  # repeat extraction time

    # Stage 3: Analytical (instrument run)
    s3_base = base_tat * 0.45
    s3_duration = stage_duration(s3_base, 0.20, is_stat, is_urgent)

    # Instrument failure — causes rerun
    analytical_fail = random.random() < INSTRUMENT_FAILURE_RATE[instrument]
    if analytical_fail:
        s3_duration += stage_duration(s3_base * 0.90, 0.15)

    # Stage 4: Post-analytical (bioinformatics + review)
    s4_base = base_tat * 0.25
    s4_duration = stage_duration(s4_base, 0.20, is_stat, is_urgent)

    # Stage 5: Report dispatch
    s5_duration = stage_duration(1.0, 0.30, is_stat, is_urgent)

    # ── Random external delay event ───────────────────────────────────────────
    delay_event_occurred = random.random() < 0.18  # 18% chance of an external delay
    delay_reason = None
    delay_hours_added = 0.0

    if delay_event_occurred:
        delay_reason = random.choice(DELAY_REASONS)
        delay_hours_added = round(np.random.uniform(2, 24), 1)
        # Apply delay to the stage most likely to be affected
        affected_stage = random.choice([2, 3, 4])
        if affected_stage == 2:
            s2_duration += delay_hours_added
        elif affected_stage == 3:
            s3_duration += delay_hours_added
        else:
            s4_duration += delay_hours_added

    # ── Build timestamps ──────────────────────────────────────────────────────
    # Each stage end = previous stage end + stage duration
    # Weekend hold applied to simulate real lab calendar

    s1_start = received_at
    s1_end   = add_weekend_hold(s1_start, s1_duration)

    s2_start = s1_end
    s2_end   = add_weekend_hold(s2_start, s2_duration)

    s3_start = s2_end
    s3_end   = add_weekend_hold(s3_start, s3_duration)

    s4_start = s3_end
    s4_end   = add_weekend_hold(s4_start, s4_duration)

    s5_start = s4_end
    s5_end   = add_weekend_hold(s5_start, s5_duration)

    completed_at = s5_end

    # ── TAT calculation ───────────────────────────────────────────────────────
    actual_tat_hours = round((completed_at - received_at).total_seconds() / 3600, 2)
    tat_met = completed_at <= deadline
    tat_breach_hours = round(max(0, (completed_at - deadline).total_seconds() / 3600), 2)

    # ── Risk score (simple rule-based, used later as a label for anomaly model) ──
    # Higher score = more at risk of delay
    risk_score = 0
    if pre_qc_fail:       risk_score += 25
    if analytical_fail:   risk_score += 20
    if delay_event_occurred: risk_score += 30
    if is_weekend(received_at): risk_score += 10
    if priority == "Routine": risk_score += 5
    risk_score = min(risk_score, 100)

    # ── Summary row ───────────────────────────────────────────────────────────
    summary = {
        "sample_id":             sample_id,
        "patient_id":            patient_id,
        "test_type":             test_type,
        "priority":              priority,
        "instrument":            instrument,
        "operator_id":           operator_id,
        "received_at":           received_at,
        "deadline":              deadline,
        "completed_at":          completed_at,
        "expected_tat_hours":    expected_tat_hours,
        "actual_tat_hours":      actual_tat_hours,
        "tat_met":               int(tat_met),
        "tat_breach_hours":      tat_breach_hours,
        "pre_qc_fail":           int(pre_qc_fail),
        "analytical_fail":       int(analytical_fail),
        "delay_event":           int(delay_event_occurred),
        "delay_reason":          delay_reason if delay_event_occurred else "None",
        "delay_hours_added":     delay_hours_added,
        "risk_score":            risk_score,
        "received_on_weekend":   int(is_weekend(received_at)),
        "stage1_duration_hours": s1_duration,
        "stage2_duration_hours": round(s2_duration, 2),
        "stage3_duration_hours": round(s3_duration, 2),
        "stage4_duration_hours": round(s4_duration, 2),
        "stage5_duration_hours": round(s5_duration, 2),
    }

    # ── Stage log rows (audit trail) ──────────────────────────────────────────
    stage_log = []
    stages = [
        ("Reception",      s1_start, s1_end,  "PASS"),
        ("Pre-analytical", s2_start, s2_end,  "FAIL" if pre_qc_fail else "PASS"),
        ("Analytical",     s3_start, s3_end,  "FAIL" if analytical_fail else "PASS"),
        ("Post-analytical",s4_start, s4_end,  "PASS"),
        ("Report Dispatch",s5_start, s5_end,  "PASS"),
    ]
    for stage_name, start, end, qc_status in stages:
        stage_log.append({
            "sample_id":   sample_id,
            "stage":       stage_name,
            "started_at":  start,
            "ended_at":    end,
            "duration_hours": round((end - start).total_seconds() / 3600, 2),
            "qc_status":   qc_status,
            "operator_id": operator_id,
        })

    return summary, stage_log


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Generating synthetic sample journey data...")
    print(f"  Samples to simulate : {N_SAMPLES}")
    print(f"  Simulation window   : {SIM_START.date()} to {SIM_END.date()}")
    print()

    summaries  = []
    stage_logs = []

    for i in range(1, N_SAMPLES + 1):
        summary, logs = simulate_sample(i)
        summaries.append(summary)
        stage_logs.extend(logs)

        if i % 100 == 0:
            print(f"  Simulated {i}/{N_SAMPLES} samples...")

    df_samples = pd.DataFrame(summaries)
    df_stages  = pd.DataFrame(stage_logs)

    # ── Save ──────────────────────────────────────────────────────────────────
    os.makedirs("data/synthetic", exist_ok=True)
    df_samples.to_csv("data/synthetic/sample_journeys.csv", index=False)
    df_stages.to_csv("data/synthetic/stage_logs.csv",       index=False)

    # ── Summary statistics ────────────────────────────────────────────────────
    print()
    print("=" * 55)
    print("  DATASET SUMMARY")
    print("=" * 55)
    print(f"  Total samples generated  : {len(df_samples)}")
    print(f"  TAT met (on time)        : {df_samples['tat_met'].sum()} ({df_samples['tat_met'].mean()*100:.1f}%)")
    print(f"  Pre-analytical QC fails  : {df_samples['pre_qc_fail'].sum()} ({df_samples['pre_qc_fail'].mean()*100:.1f}%)")
    print(f"  Analytical failures      : {df_samples['analytical_fail'].sum()} ({df_samples['analytical_fail'].mean()*100:.1f}%)")
    print(f"  Delay events             : {df_samples['delay_event'].sum()} ({df_samples['delay_event'].mean()*100:.1f}%)")
    print(f"  Avg actual TAT (hours)   : {df_samples['actual_tat_hours'].mean():.1f}")
    print()
    print("  Priority breakdown:")
    for p, count in df_samples['priority'].value_counts().items():
        print(f"    {p:<10} : {count} samples")
    print()
    print("  Test type breakdown:")
    for t, count in df_samples['test_type'].value_counts().items():
        print(f"    {t:<30} : {count} samples")
    print()
    print(f"  Saved: data/synthetic/sample_journeys.csv  ({len(df_samples)} rows)")
    print(f"  Saved: data/synthetic/stage_logs.csv       ({len(df_stages)} rows)")
    print("=" * 55)


if __name__ == "__main__":
    main()
