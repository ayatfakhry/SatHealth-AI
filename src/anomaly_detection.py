"""
anomaly_detection.py
====================
Anomaly detection for satellite telemetry using:
  1. Isolation Forest (unsupervised, multivariate)
  2. Z-Score detector (statistical, per-channel)
  3. Hybrid ensemble combining both scores

The detector is designed to operate on preprocessed feature matrices
and returns anomaly scores, binary flags, and per-channel contributions.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from typing import Dict, List, Optional, Tuple
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger("AnomalyDetection")


# ──────────────────────────────────────────────
# Z-Score detector (baseline / interpretable)
# ──────────────────────────────────────────────

class ZScoreDetector:
    """
    Statistical anomaly detector using per-channel rolling Z-scores.

    Parameters
    ----------
    threshold : float
        Z-score threshold above which a sample is flagged.
    window : int
        Rolling window size for computing channel statistics.
    min_channels_flagged : int
        Minimum number of channels exceeding threshold to flag a sample.
    """

    def __init__(
        self,
        threshold: float = 3.5,
        window: int = 50,
        min_channels_flagged: int = 1,
    ):
        self.threshold = threshold
        self.window = window
        self.min_channels_flagged = min_channels_flagged
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "ZScoreDetector":
        """Compute global mean and std from training data."""
        self._mean = np.mean(X, axis=0)
        self._std  = np.std(X, axis=0) + 1e-9
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """
        Compute per-sample anomaly scores (max Z-score across channels).

        Returns
        -------
        np.ndarray, shape (n_samples,)
        """
        z = np.abs((X - self._mean) / self._std)
        return z.max(axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Binary anomaly flags (1=anomaly, 0=normal).

        Returns
        -------
        np.ndarray, shape (n_samples,)
        """
        z = np.abs((X - self._mean) / self._std)
        n_flagged = (z > self.threshold).sum(axis=1)
        return (n_flagged >= self.min_channels_flagged).astype(int)

    def channel_scores(self, X: np.ndarray) -> np.ndarray:
        """Return Z-scores per sample per channel."""
        return np.abs((X - self._mean) / self._std)


# ──────────────────────────────────────────────
# Isolation Forest wrapper
# ──────────────────────────────────────────────

class IsolationForestDetector:
    """
    Isolation Forest based anomaly detector.

    Wraps sklearn's IsolationForest with a normalised score output.

    Parameters
    ----------
    contamination : float
        Expected fraction of anomalies in training data.
    n_estimators : int
        Number of trees in the forest.
    max_samples : int or 'auto'
        Subsampling size per tree.
    random_state : int
    """

    def __init__(
        self,
        contamination: float = 0.1,
        n_estimators: int = 200,
        max_samples: int = 256,
        random_state: int = 42,
    ):
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=-1,
        )
        self._score_scaler = MinMaxScaler()

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        """Fit Isolation Forest on training data."""
        self.model.fit(X)
        raw_scores = -self.model.score_samples(X).reshape(-1, 1)
        self._score_scaler.fit(raw_scores)
        logger.info(
            f"IsolationForest fitted | n_estimators={self.model.n_estimators} | "
            f"samples={X.shape[0]} | features={X.shape[1]}"
        )
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """
        Normalised anomaly score in [0, 1].
        Higher = more anomalous.
        """
        raw = -self.model.score_samples(X).reshape(-1, 1)
        return self._score_scaler.transform(raw).flatten()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Binary predictions (1=anomaly, 0=normal).
        Uses the contamination threshold internally.
        """
        preds = self.model.predict(X)          # sklearn: -1=anomaly, 1=normal
        return ((preds == -1).astype(int))


# ──────────────────────────────────────────────
# Hybrid Ensemble Detector
# ──────────────────────────────────────────────

class HybridAnomalyDetector:
    """
    Ensemble anomaly detector combining Isolation Forest and Z-Score methods.

    The final anomaly score is a weighted combination:
        score = w_if * score_IF + w_zs * score_ZS

    A sample is flagged as anomalous if the combined score exceeds
    `threshold` (between 0 and 1).

    Parameters
    ----------
    contamination : float
        Expected anomaly fraction (passed to Isolation Forest).
    if_weight : float
        Weight for Isolation Forest score contribution.
    zs_weight : float
        Weight for Z-Score score contribution.
    threshold : float
        Combined score threshold for binary classification.
    zs_threshold : float
        Z-score threshold for ZScoreDetector.
    n_estimators : int
    random_state : int
    """

    def __init__(
        self,
        contamination: float = 0.1,
        if_weight: float = 0.6,
        zs_weight: float = 0.4,
        threshold: float = 0.5,
        zs_threshold: float = 3.5,
        n_estimators: int = 200,
        random_state: int = 42,
    ):
        self.if_detector = IsolationForestDetector(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
        )
        self.zs_detector = ZScoreDetector(threshold=zs_threshold)
        self.if_weight  = if_weight
        self.zs_weight  = zs_weight
        self.threshold  = threshold
        self._zs_scaler = MinMaxScaler()
        self._fitted    = False

    def fit(self, X: np.ndarray) -> "HybridAnomalyDetector":
        """Fit both detectors on training data."""
        logger.info(f"Fitting HybridAnomalyDetector on {X.shape} data...")
        self.if_detector.fit(X)
        self.zs_detector.fit(X)

        # Calibrate Z-score normalisation range using training scores
        zs_raw = self.zs_detector.score(X).reshape(-1, 1)
        self._zs_scaler.fit(zs_raw)
        self._fitted = True
        return self

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Combined anomaly scores in [0, 1].

        Returns
        -------
        np.ndarray, shape (n_samples,)
        """
        if_scores = self.if_detector.score(X)
        zs_raw    = self.zs_detector.score(X).reshape(-1, 1)
        zs_scores = np.clip(self._zs_scaler.transform(zs_raw).flatten(), 0, 1)

        combined = self.if_weight * if_scores + self.zs_weight * zs_scores
        return np.clip(combined, 0, 1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Binary anomaly labels (1=anomaly, 0=normal).

        Returns
        -------
        np.ndarray, shape (n_samples,)
        """
        return (self.anomaly_scores(X) >= self.threshold).astype(int)

    def predict_with_scores(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Full prediction output with component scores.

        Returns
        -------
        combined_scores : np.ndarray
        if_scores       : np.ndarray
        zs_scores       : np.ndarray
        binary_flags    : np.ndarray
        """
        if_scores = self.if_detector.score(X)
        zs_raw    = self.zs_detector.score(X).reshape(-1, 1)
        zs_scores = np.clip(self._zs_scaler.transform(zs_raw).flatten(), 0, 1)
        combined  = np.clip(self.if_weight * if_scores + self.zs_weight * zs_scores, 0, 1)
        flags     = (combined >= self.threshold).astype(int)
        return combined, if_scores, zs_scores, flags

    def evaluate(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Compute detection performance metrics.

        Parameters
        ----------
        X : np.ndarray
        y_true : np.ndarray
            Ground truth binary labels (1=anomaly).
        threshold : float, optional
            Override instance threshold.

        Returns
        -------
        dict with keys: precision, recall, f1, false_alarm_rate, auc_roc
        """
        from sklearn.metrics import (
            precision_score, recall_score, f1_score, roc_auc_score,
        )

        scores = self.anomaly_scores(X)
        thr    = threshold or self.threshold
        preds  = (scores >= thr).astype(int)

        # Binary labels: treat label ≥1 as anomaly
        y_bin = (y_true >= 1).astype(int)

        n_pos = y_bin.sum()
        n_neg = len(y_bin) - n_pos

        try:
            auc = roc_auc_score(y_bin, scores)
        except Exception:
            auc = float("nan")

        false_positives = ((preds == 1) & (y_bin == 0)).sum()
        far = false_positives / n_neg if n_neg > 0 else 0.0

        metrics = {
            "precision":       float(precision_score(y_bin, preds, zero_division=0)),
            "recall":          float(recall_score(y_bin, preds, zero_division=0)),
            "f1":              float(f1_score(y_bin, preds, zero_division=0)),
            "false_alarm_rate": float(far),
            "auc_roc":         float(auc),
            "n_anomalies_detected": int(preds.sum()),
            "n_true_anomalies":     int(n_pos),
        }

        logger.info(
            f"Anomaly Detection Evaluation | "
            f"F1={metrics['f1']:.3f} | "
            f"Recall={metrics['recall']:.3f} | "
            f"FAR={metrics['false_alarm_rate']:.3f} | "
            f"AUC={metrics['auc_roc']:.3f}"
        )
        return metrics

    def detection_latency(
        self,
        scores: np.ndarray,
        y_true: np.ndarray,
        max_latency_samples: int = 100,
    ) -> float:
        """
        Estimate average detection latency (samples from fault onset to detection).

        Parameters
        ----------
        scores : np.ndarray
            Anomaly scores.
        y_true : np.ndarray
            Ground truth labels.
        max_latency_samples : int
            Maximum window to search for detection after fault onset.

        Returns
        -------
        float : mean latency in samples (NaN if no faults detected)
        """
        y_bin   = (y_true >= 1).astype(int)
        preds   = (scores >= self.threshold).astype(int)
        latencies = []

        i = 0
        while i < len(y_bin):
            if y_bin[i] == 1:
                # Find fault onset
                onset = i
                # Search for first detection within max_latency_samples
                end = min(onset + max_latency_samples, len(preds))
                detected = np.where(preds[onset:end] == 1)[0]
                if len(detected) > 0:
                    latencies.append(int(detected[0]))
                # Skip ahead past this fault region
                while i < len(y_bin) and y_bin[i] == 1:
                    i += 1
            else:
                i += 1

        if latencies:
            return float(np.mean(latencies))
        return float("nan")


# ──────────────────────────────────────────────
# Convenience function
# ──────────────────────────────────────────────

def run_anomaly_detection(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    contamination: float = 0.1,
    threshold: float = 0.5,
) -> Tuple[HybridAnomalyDetector, Dict[str, float], np.ndarray]:
    """
    Fit and evaluate the hybrid anomaly detector.

    Returns
    -------
    detector : HybridAnomalyDetector
    metrics  : dict
    scores   : np.ndarray (test anomaly scores)
    """
    detector = HybridAnomalyDetector(
        contamination=contamination,
        threshold=threshold,
    )
    detector.fit(X_train)
    scores, _, _, _ = detector.predict_with_scores(X_test)
    metrics = detector.evaluate(X_test, y_test)
    return detector, metrics, scores


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from src.telemetry_generator import generate_telemetry
    from src.preprocessing import TelemetryPreprocessor

    df, _, _ = generate_telemetry(n_samples=800)
    prep = TelemetryPreprocessor()
    train_df, test_df, X_train, X_test = prep.fit_transform(df)

    y_test = test_df["label"].values
    detector, metrics, scores = run_anomaly_detection(X_train, X_test, y_test)
    print("Metrics:", metrics)
