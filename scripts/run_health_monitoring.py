"""
run_health_monitoring.py
========================
Standalone health monitoring script — simulates a real-time monitoring loop
by processing telemetry in chunks (windows) and generating per-window alerts.

This script demonstrates how SatHealth AI would operate in a streaming
or near-real-time deployment context.

Usage:
    python scripts/run_health_monitoring.py [--window-size N] [--samples N]
"""

import os
import sys
import time
import argparse
import logging
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.telemetry_generator import generate_telemetry
from src.preprocessing import TelemetryPreprocessor
from src.anomaly_detection import HybridAnomalyDetector
from src.failure_prediction import FailurePredictor
from src.health_score import HealthScoreEngine, SUBSYSTEM_WEIGHTS
from src.alert_system import AlertSystem

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("Monitor")

RESULTS_DIR = os.path.join(ROOT, "results")


# ──────────────────────────────────────────────
# Colour helpers for terminal
# ──────────────────────────────────────────────

class C:
    RESET  = "\033[0m"
    RED    = "\033[91m"
    YELLOW = "\033[93m"
    GREEN  = "\033[92m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    DIM    = "\033[2m"

def health_color(score: float) -> str:
    if score >= 75: return C.GREEN
    if score >= 60: return C.CYAN
    if score >= 40: return C.YELLOW
    return C.RED

def level_color(level: str) -> str:
    return {
        "CRITICAL": C.RED + C.BOLD,
        "WARNING":  C.YELLOW,
        "CAUTION":  C.CYAN,
        "INFO":     C.GREEN,
    }.get(level, C.RESET)

def bar(score: float, width: int = 20) -> str:
    filled = int(score / 100 * width)
    empty  = width - filled
    return "█" * filled + "░" * empty


# ──────────────────────────────────────────────
# Monitoring loop
# ──────────────────────────────────────────────

def run_monitoring(args):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"\n{C.BOLD}{C.CYAN}{'═'*65}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}   🛰️  SatHealth AI — Real-Time Monitoring Simulation{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'═'*65}{C.RESET}\n")

    # ── 1. Generate data ──────────────────────────────────────────────
    logger.info("Generating telemetry dataset...")
    df, metadata, fault_summary = generate_telemetry(
        n_samples=args.samples,
        seed=args.seed,
        fault_density=args.fault_density,
    )

    # ── 2. Fit models on first 60% (training phase) ───────────────────
    train_cutoff = int(len(df) * 0.60)
    train_df_raw = df.iloc[:train_cutoff].copy()
    monitor_df   = df.iloc[train_cutoff:].copy().reset_index(drop=True)

    logger.info(f"Training on {train_cutoff} samples, monitoring {len(monitor_df)} samples...")

    preprocessor = TelemetryPreprocessor(window=30, lag_steps=[1, 5, 10])
    _, _, X_train, _ = preprocessor.fit_transform(train_df_raw)
    y_train = train_df_raw["label"].values[:len(X_train)]

    detector  = HybridAnomalyDetector(contamination=0.10)
    detector.fit(X_train)

    predictor = FailurePredictor(n_estimators=100, lookahead=15)
    predictor.fit(X_train, y_train, feature_names=preprocessor.engineered_cols_)

    health_engine = HealthScoreEngine(metadata)
    alert_system  = AlertSystem(log_dir=RESULTS_DIR, cooldown_samples=10)

    subsystems = list(SUBSYSTEM_WEIGHTS.keys())

    # ── 3. Windowed monitoring loop ───────────────────────────────────
    window_size = args.window_size
    n_windows   = len(monitor_df) // window_size
    history: list = []

    logger.info(f"Starting monitoring loop: {n_windows} windows × {window_size} samples each\n")
    time.sleep(0.5)

    for win_idx in range(n_windows):
        start = win_idx * window_size
        end   = start + window_size
        chunk = monitor_df.iloc[start:end].copy()

        # Preprocess window
        _, X_chunk = preprocessor.transform(chunk)
        if len(X_chunk) == 0:
            continue

        # Scores
        a_scores = detector.anomaly_scores(X_chunk)
        f_probs  = predictor.failure_probability(X_chunk)

        a_mean = float(a_scores.mean())
        f_mean = float(f_probs.mean())

        # Health scores
        sub_sc   = health_engine.compute_subsystem_scores(chunk, a_scores, f_probs, smooth=True)
        overall  = health_engine.compute_overall_score(sub_sc)
        o_latest = float(overall[-1])

        history.append({
            "window": win_idx,
            "anomaly_mean": a_mean,
            "fail_prob_mean": f_mean,
            "overall_health": o_latest,
        })

        # Generate alerts for last sample in window
        ts = pd.Timestamp(chunk["timestamp"].iloc[-1]).to_pydatetime()
        window_alerts = []
        for sys in subsystems:
            h_sc = float(sub_sc[sys][-1]) if sys in sub_sc else 80.0
            alert = alert_system.process_sample(
                idx=start + window_size - 1,
                timestamp=ts,
                subsystem=sys,
                health_score=h_sc,
                anomaly_score=a_mean,
                failure_prob=f_mean,
            )
            if alert:
                window_alerts.append(alert)

        # ── Terminal output ───────────────────────────────────────────
        oc = health_color(o_latest)
        print(f"\r{C.BOLD}Window {win_idx+1:3d}/{n_windows}{C.RESET}  "
              f"│  Overall: {oc}{o_latest:5.1f}{C.RESET} {oc}{bar(o_latest)}{C.RESET}  "
              f"│  AnomalyScore: {a_mean:.3f}  │  FailProb: {f_mean:.3f}",
              end="")

        if window_alerts:
            print()
            for alert in window_alerts:
                lc = level_color(alert.level)
                print(f"   {lc}▶ {alert.level:8s} │ {alert.subsystem:14s} │ {alert.message[:80]}{C.RESET}")

        if args.delay > 0:
            time.sleep(args.delay)

    print(f"\n\n{C.BOLD}Monitoring loop complete.{C.RESET}")

    # ── 4. Final summary ──────────────────────────────────────────────
    hist_df = pd.DataFrame(history)
    print(f"\n{C.BOLD}{'─'*60}{C.RESET}")
    print(f"{C.BOLD}  MONITORING SESSION SUMMARY{C.RESET}")
    print(f"{'─'*60}")
    print(f"  Windows processed  : {n_windows}")
    print(f"  Mean overall health: {hist_df['overall_health'].mean():.1f}/100")
    print(f"  Min overall health : {hist_df['overall_health'].min():.1f}/100")
    print(f"  Mean anomaly score : {hist_df['anomaly_mean'].mean():.4f}")
    print(f"  Mean fail prob     : {hist_df['fail_prob_mean'].mean():.4f}")
    print(f"  Total alerts       : {len(alert_system.alerts)}")

    alert_system.print_summary()
    alert_system.generate_report(
        output_path=os.path.join(RESULTS_DIR, "monitoring_report.txt")
    )

    alerts_path = os.path.join(RESULTS_DIR, "monitoring_alerts.csv")
    alert_system.to_dataframe().to_csv(alerts_path, index=False)
    logger.info(f"Alerts saved → {alerts_path}")

    return hist_df


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="SatHealth AI — Real-Time Monitoring Simulator")
    p.add_argument("--samples",       type=int,   default=1500, help="Total telemetry samples")
    p.add_argument("--window-size",   type=int,   default=30,   help="Samples per monitoring window")
    p.add_argument("--seed",          type=int,   default=42,   help="Random seed")
    p.add_argument("--fault-density", type=float, default=0.15, help="Fault injection density")
    p.add_argument("--delay",         type=float, default=0.0,  help="Seconds between windows (0=fastest)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_monitoring(args)
