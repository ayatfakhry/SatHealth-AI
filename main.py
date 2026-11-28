"""
main.py
=======
SatHealth AI — Full Pipeline Entry Point

Executes the complete satellite health monitoring pipeline:
  1.  Generate synthetic telemetry
  2.  Save sample dataset to data/
  3.  Preprocess & engineer features
  4.  Train & evaluate anomaly detector
  5.  Train & evaluate failure predictor
  6.  Compute subsystem health scores
  7.  Generate alerts
  8.  Produce all visualisations
  9.  Write health report

Usage:
    python main.py [--samples N] [--seed S] [--fault-density F] [--no-plots]
"""

import os
import sys
import time
import argparse
import logging
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Logging setup ───────────────────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s  %(levelname)-8s  %(name)-22s  %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT,
                    datefmt="%H:%M:%S")
logger = logging.getLogger("SatHealthAI")

# ── Path setup ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.telemetry_generator import generate_telemetry
from src.preprocessing import TelemetryPreprocessor
from src.anomaly_detection import run_anomaly_detection
from src.failure_prediction import run_failure_prediction
from src.health_score import compute_health_scores, HealthScoreEngine
from src.alert_system import AlertSystem
from src.visualization import (
    plot_telemetry_dashboard,
    plot_anomaly_detection,
    plot_failure_prediction,
    plot_health_scores,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_overall_health_timeline,
)

RESULTS_DIR = os.path.join(ROOT, "results")
DATA_DIR    = os.path.join(ROOT, "data")


# ──────────────────────────────────────────────
# Pipeline Banner
# ──────────────────────────────────────────────

BANNER = r"""
╔══════════════════════════════════════════════════════════════╗
║   ███████╗ █████╗ ████████╗██╗  ██╗███████╗ █████╗ ██╗     ║
║   ██╔════╝██╔══██╗╚══██╔══╝██║  ██║██╔════╝██╔══██╗██║     ║
║   ███████╗███████║   ██║   ███████║█████╗  ███████║██║     ║
║   ╚════██║██╔══██║   ██║   ██╔══██║██╔══╝  ██╔══██║██║     ║
║   ███████║██║  ██║   ██║   ██║  ██║███████╗██║  ██║███████╗║
║   ╚══════╝╚═╝  ╚═╝   ╚═╝   ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚══════╝║
║                                                              ║
║         🛰️  Predictive Satellite Health Monitoring           ║
║              AI-powered · Research Grade · v1.0              ║
╚══════════════════════════════════════════════════════════════╝
"""


# ──────────────────────────────────────────────
# Argument parser
# ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="SatHealth AI — Satellite Predictive Health Monitoring System"
    )
    parser.add_argument("--samples",       type=int,   default=2000,
                        help="Number of telemetry samples to generate (default: 2000)")
    parser.add_argument("--seed",          type=int,   default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--fault-density", type=float, default=0.15,
                        help="Fraction of time affected by faults (default: 0.15)")
    parser.add_argument("--sample-rate",   type=int,   default=10,
                        help="Telemetry sampling interval in seconds (default: 10)")
    parser.add_argument("--window",        type=int,   default=30,
                        help="Rolling window for preprocessing (default: 30)")
    parser.add_argument("--lookahead",     type=int,   default=20,
                        help="Failure prediction look-ahead in samples (default: 20)")
    parser.add_argument("--contamination", type=float, default=0.10,
                        help="Expected anomaly fraction for Isolation Forest (default: 0.10)")
    parser.add_argument("--no-plots",      action="store_true",
                        help="Skip plot generation (faster, text output only)")
    return parser.parse_args()


# ──────────────────────────────────────────────
# Pipeline stages
# ──────────────────────────────────────────────

def stage_banner(num: int, title: str):
    logger.info(f"{'─'*60}")
    logger.info(f"  STAGE {num}: {title}")
    logger.info(f"{'─'*60}")


def run_pipeline(args):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR,    exist_ok=True)
    t_start = time.time()

    print(BANNER)

    # ── Stage 1: Data generation ─────────────────────────────────────────
    stage_banner(1, "Telemetry Generation")
    df, metadata, fault_summary = generate_telemetry(
        n_samples=args.samples,
        sample_rate_sec=args.sample_rate,
        seed=args.seed,
        fault_density=args.fault_density,
    )

    # Save sample data
    data_path = os.path.join(DATA_DIR, "telemetry_sample.csv")
    df.to_csv(data_path, index=False)
    logger.info(f"Sample telemetry saved → {data_path}")
    fault_summary_path = os.path.join(DATA_DIR, "fault_events.csv")
    fault_summary.to_csv(fault_summary_path, index=False)
    logger.info(f"Fault events saved     → {fault_summary_path}")
    logger.info(f"Dataset shape: {df.shape} | Fault rate: {(df['label']>0).mean():.2%}")

    # ── Stage 2: Preprocessing ───────────────────────────────────────────
    stage_banner(2, "Feature Engineering & Preprocessing")
    preprocessor = TelemetryPreprocessor(
        window=args.window,
        lag_steps=[1, 5, 10, 30],
        test_ratio=0.25,
    )
    train_df, test_df, X_train, X_test = preprocessor.fit_transform(df)
    y_train = train_df["label"].values
    y_test  = test_df["label"].values
    logger.info(f"X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    logger.info(f"Features engineered: {preprocessor.n_features}")
    logger.info(f"Train fault rate: {(y_train>0).mean():.2%}  |  Test fault rate: {(y_test>0).mean():.2%}")

    # ── Stage 3: Anomaly Detection ───────────────────────────────────────
    stage_banner(3, "Anomaly Detection (Isolation Forest + Z-Score)")
    detector, ad_metrics, anomaly_scores = run_anomaly_detection(
        X_train, X_test, y_test,
        contamination=args.contamination,
        threshold=0.5,
    )
    binary_flags = (anomaly_scores >= 0.5).astype(int)
    latency = detector.detection_latency(anomaly_scores, y_test)

    logger.info(f"Anomaly Detection Results:")
    logger.info(f"  Precision : {ad_metrics['precision']:.4f}")
    logger.info(f"  Recall    : {ad_metrics['recall']:.4f}")
    logger.info(f"  F1 Score  : {ad_metrics['f1']:.4f}")
    logger.info(f"  AUC-ROC   : {ad_metrics['auc_roc']:.4f}")
    logger.info(f"  FAR       : {ad_metrics['false_alarm_rate']:.4f}")
    logger.info(f"  Avg Latency: {latency:.1f} samples")

    # ── Stage 4: Failure Prediction ──────────────────────────────────────
    stage_banner(4, "Failure Prediction (Random Forest)")
    predictor, fp_metrics, pred_df = run_failure_prediction(
        X_train, y_train, X_test, y_test,
        feature_names=preprocessor.engineered_cols_,
        lookahead=args.lookahead,
    )
    failure_probs  = pred_df["failure_prob"].values
    pred_labels    = np.array([
        {"Normal": 0, "Degraded": 1, "Critical": 2}.get(s, 0)
        for s in pred_df["predicted_state"].values
    ])

    logger.info(f"Failure Prediction Results:")
    logger.info(f"  Macro F1      : {fp_metrics['macro_f1']:.4f}")
    logger.info(f"  AUC-ROC (macro): {fp_metrics['auc_roc_macro']:.4f}")
    logger.info(f"  Binary Recall : {fp_metrics['binary_recall']:.4f}")
    logger.info(f"  Binary Precision: {fp_metrics['binary_precision']:.4f}")

    top_feats = predictor.top_features(20)
    logger.info(f"Top 5 features:\n{top_feats.head(5).to_string(index=False)}")

    # ── Stage 5: Health Scoring ──────────────────────────────────────────
    stage_banner(5, "Health Score Computation")

    # Use raw telemetry columns from test split (need original channels)
    raw_test_cols = [c for c in df.columns if c not in ("timestamp", "label")]
    n_test = len(test_df)
    test_raw_df = df.iloc[-n_test:].reset_index(drop=True)

    engine = HealthScoreEngine(metadata)
    sub_scores  = engine.compute_subsystem_scores(
        test_raw_df, anomaly_scores, failure_probs
    )
    overall_sc  = engine.compute_overall_score(sub_scores)
    status_df   = engine.current_status(sub_scores, overall_sc)
    health_hist = engine.score_history_df(
        test_df["timestamp"].reset_index(drop=True),
        sub_scores, overall_sc
    )

    logger.info("\nCurrent Subsystem Health Status:")
    logger.info("\n" + status_df.to_string(index=False))
    logger.info(f"\nOverall Spacecraft Health: {overall_sc[-1]:.1f}/100")

    # ── Stage 6: Alert Generation ─────────────────────────────────────────
    stage_banner(6, "Alert Generation")
    alert_system = AlertSystem(log_dir=RESULTS_DIR, cooldown_samples=15)
    alerts_df = alert_system.process_full_timeseries(
        timestamps=test_df["timestamp"].reset_index(drop=True),
        subsystem_health=sub_scores,
        anomaly_scores=anomaly_scores,
        failure_probs=failure_probs,
        step=3,
    )
    alert_system.print_summary()
    report = alert_system.generate_report(
        output_path=os.path.join(RESULTS_DIR, "health_report.txt")
    )

    # ── Stage 7: Visualisations ───────────────────────────────────────────
    if not args.no_plots:
        stage_banner(7, "Generating Visualisations")

        logger.info("  [1/7] Telemetry Dashboard...")
        plot_telemetry_dashboard(
            df.iloc[-n_test:].reset_index(drop=True),
            output_path=os.path.join(RESULTS_DIR, "telemetry_dashboard.png"),
        )

        logger.info("  [2/7] Anomaly Detection...")
        plot_anomaly_detection(
            timestamps=test_df["timestamp"].reset_index(drop=True),
            anomaly_scores=anomaly_scores,
            y_true=y_test,
            binary_flags=binary_flags,
            threshold=0.5,
            output_path=os.path.join(RESULTS_DIR, "anomaly_detection.png"),
        )

        logger.info("  [3/7] Failure Prediction Timeline...")
        plot_failure_prediction(
            timestamps=test_df["timestamp"].reset_index(drop=True),
            failure_probs=failure_probs,
            y_true=y_test,
            pred_labels=pred_labels,
            output_path=os.path.join(RESULTS_DIR, "failure_prediction.png"),
        )

        logger.info("  [4/7] Health Score Trends...")
        plot_health_scores(
            health_df=health_hist,
            output_path=os.path.join(RESULTS_DIR, "health_scores.png"),
        )

        logger.info("  [5/7] Confusion Matrix...")
        cm = fp_metrics["confusion_matrix"]
        classes_present = sorted(set(y_test))
        class_names = ["Normal", "Degraded", "Critical"][:len(classes_present)]
        plot_confusion_matrix(
            cm=cm,
            class_names=class_names,
            output_path=os.path.join(RESULTS_DIR, "confusion_matrix.png"),
        )

        logger.info("  [6/7] Feature Importance...")
        plot_feature_importance(
            feature_names=preprocessor.engineered_cols_,
            importances=predictor.feature_importances_,
            top_n=20,
            output_path=os.path.join(RESULTS_DIR, "feature_importance.png"),
        )

        logger.info("  [7/7] Overall Health Timeline...")
        plot_overall_health_timeline(
            health_df=health_hist,
            alerts_df=alerts_df,
            output_path=os.path.join(RESULTS_DIR, "overall_health_timeline.png"),
        )

    # ── Final Summary ─────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    logger.info(f"{'═'*60}")
    logger.info(f"  ✅  Pipeline Complete in {elapsed:.1f}s")
    logger.info(f"{'═'*60}")
    logger.info(f"  Results directory : {RESULTS_DIR}/")
    logger.info(f"  Data directory    : {DATA_DIR}/")
    logger.info(f"  Alert log         : {RESULTS_DIR}/alerts.log")
    logger.info(f"  Health report     : {RESULTS_DIR}/health_report.txt")

    # Return all artifacts for programmatic use
    return {
        "df":             df,
        "metadata":       metadata,
        "fault_summary":  fault_summary,
        "train_df":       train_df,
        "test_df":        test_df,
        "X_train":        X_train,
        "X_test":         X_test,
        "y_train":        y_train,
        "y_test":         y_test,
        "preprocessor":   preprocessor,
        "detector":       detector,
        "predictor":      predictor,
        "anomaly_scores": anomaly_scores,
        "failure_probs":  failure_probs,
        "sub_scores":     sub_scores,
        "overall_sc":     overall_sc,
        "health_hist":    health_hist,
        "status_df":      status_df,
        "alerts_df":      alerts_df,
        "ad_metrics":     ad_metrics,
        "fp_metrics":     fp_metrics,
    }


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    results = run_pipeline(args)
