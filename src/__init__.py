"""
SatHealth AI — src package
"""
from .telemetry_generator import TelemetryGenerator, generate_telemetry
from .preprocessing import TelemetryPreprocessor
from .anomaly_detection import HybridAnomalyDetector, run_anomaly_detection
from .failure_prediction import FailurePredictor, run_failure_prediction
from .health_score import HealthScoreEngine, compute_health_scores
from .alert_system import AlertSystem
from .visualization import (
    plot_telemetry_dashboard,
    plot_anomaly_detection,
    plot_failure_prediction,
    plot_health_scores,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_overall_health_timeline,
)

__all__ = [
    "TelemetryGenerator", "generate_telemetry",
    "TelemetryPreprocessor",
    "HybridAnomalyDetector", "run_anomaly_detection",
    "FailurePredictor", "run_failure_prediction",
    "HealthScoreEngine", "compute_health_scores",
    "AlertSystem",
    "plot_telemetry_dashboard",
    "plot_anomaly_detection",
    "plot_failure_prediction",
    "plot_health_scores",
    "plot_confusion_matrix",
    "plot_feature_importance",
    "plot_overall_health_timeline",
]
