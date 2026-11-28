"""
health_score.py
===============
Satellite subsystem health scoring engine.

Computes a composite health score (0–100) for each subsystem and the
overall spacecraft, using a combination of:
  - Nominal range violations
  - Anomaly score contribution
  - Failure probability contribution
  - Trend penalty (sustained degradation)
  - Cross-subsystem dependency penalties

Score interpretation:
  90–100 : Excellent
  75–89  : Good
  60–74  : Caution
  40–59  : Warning
  0–39   : Critical
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger("HealthScore")

# Subsystem weight in overall spacecraft health (must sum to 1.0)
SUBSYSTEM_WEIGHTS: Dict[str, float] = {
    "power":         0.25,
    "thermal":       0.15,
    "adcs":          0.20,
    "communication": 0.15,
    "payload":       0.15,
    "propulsion":    0.10,
}

HEALTH_THRESHOLDS = {
    "excellent": 90,
    "good":      75,
    "caution":   60,
    "warning":   40,
    "critical":  0,
}

SCORE_LABELS = [
    (90, "Excellent 🟢"),
    (75, "Good 🟢"),
    (60, "Caution 🟡"),
    (40, "Warning 🟠"),
    (0,  "Critical 🔴"),
]


def score_label(score: float) -> str:
    """Map a score value to its text label."""
    for threshold, label in SCORE_LABELS:
        if score >= threshold:
            return label
    return "Critical 🔴"


# ──────────────────────────────────────────────
# Nominal range checker
# ──────────────────────────────────────────────

class NominalRangeChecker:
    """Checks each telemetry value against its nominal range."""

    def __init__(self, metadata: pd.DataFrame):
        """
        Parameters
        ----------
        metadata : pd.DataFrame
            Channel metadata from TelemetryGenerator.get_column_metadata()
            Columns: subsystem, channel, column, nominal_low, nominal_high
        """
        self.meta = metadata.set_index("column")

    def compute_violation_score(self, df: pd.DataFrame) -> pd.Series:
        """
        Compute per-sample nominal violation score (0=all ok, 1=all violated).

        Returns
        -------
        pd.Series, shape (n_samples,)
        """
        violations = []
        available_cols = [c for c in self.meta.index if c in df.columns]

        for col in available_cols:
            lo  = self.meta.loc[col, "nominal_low"]
            hi  = self.meta.loc[col, "nominal_high"]
            std = self.meta.loc[col, "noise_std"]
            margin = 3 * std  # Allow 3-sigma tolerance

            v = df[col].apply(
                lambda x: max(0, (x - (hi + margin)) / (std + 1e-9))
                          if x > hi
                          else max(0, ((lo - margin) - x) / (std + 1e-9))
                          if x < lo else 0.0
            )
            violations.append(np.clip(v.values, 0, 5))

        if not violations:
            return pd.Series(np.zeros(len(df)), index=df.index)

        stacked = np.array(violations)
        # Mean violation across channels, scaled to [0, 1]
        return pd.Series(np.clip(stacked.mean(axis=0) / 2.0, 0, 1), index=df.index)

    def per_subsystem_violation(
        self, df: pd.DataFrame, subsystem: str
    ) -> pd.Series:
        """Nominal violation score for one subsystem."""
        sys_cols = [c for c in self.meta.index if c.startswith(f"{subsystem}__") and c in df.columns]
        if not sys_cols:
            return pd.Series(np.zeros(len(df)), index=df.index)

        violations = []
        for col in sys_cols:
            lo  = self.meta.loc[col, "nominal_low"]
            hi  = self.meta.loc[col, "nominal_high"]
            std = self.meta.loc[col, "noise_std"] + 1e-9
            margin = 3 * std
            v = np.clip(
                np.where(df[col].values > hi + margin,
                         (df[col].values - (hi + margin)) / std,
                         np.where(df[col].values < lo - margin,
                                  ((lo - margin) - df[col].values) / std,
                                  0.0)),
                0, 5,
            )
            violations.append(v)

        stacked = np.array(violations)
        return pd.Series(np.clip(stacked.mean(axis=0) / 2.0, 0, 1), index=df.index)


# ──────────────────────────────────────────────
# Health Score Engine
# ──────────────────────────────────────────────

class HealthScoreEngine:
    """
    Computes health scores for each satellite subsystem and the spacecraft overall.

    The health score formula per sample:
        raw_score = 100
                  - 40 * anomaly_score       (anomaly penalty)
                  - 30 * failure_prob        (failure probability penalty)
                  - 20 * violation_score     (nominal range penalty)
                  - 10 * trend_penalty       (sustained degradation penalty)

    Subsystem scores are aggregated with SUBSYSTEM_WEIGHTS for the overall score.

    Parameters
    ----------
    metadata : pd.DataFrame
        Channel metadata (from TelemetryGenerator).
    trend_window : int
        Window size for computing trend (sustained degradation) penalty.
    smoothing_alpha : float
        EMA smoothing factor for final score (0=no smoothing, 1=no change).
    """

    def __init__(
        self,
        metadata: pd.DataFrame,
        trend_window: int = 30,
        smoothing_alpha: float = 0.3,
    ):
        self.metadata = metadata
        self.range_checker = NominalRangeChecker(metadata)
        self.trend_window  = trend_window
        self.alpha         = smoothing_alpha
        self.subsystems    = list(SUBSYSTEM_WEIGHTS.keys())

    def _trend_penalty(self, scores_1d: np.ndarray) -> np.ndarray:
        """
        Penalty for sustained elevated anomaly scores.
        Returns values in [0, 1].
        """
        w = self.trend_window
        rolled = pd.Series(scores_1d).rolling(w, min_periods=1).mean().values
        return np.clip(rolled, 0, 1)

    def _ema_smooth(self, x: np.ndarray) -> np.ndarray:
        """Exponential moving average smoothing."""
        result = np.zeros_like(x)
        result[0] = x[0]
        for i in range(1, len(x)):
            result[i] = self.alpha * x[i] + (1 - self.alpha) * result[i - 1]
        return result

    def compute_subsystem_scores(
        self,
        df: pd.DataFrame,
        anomaly_scores: np.ndarray,
        failure_probs: np.ndarray,
        smooth: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Compute health score time series for each subsystem.

        Parameters
        ----------
        df : pd.DataFrame
            Raw telemetry (with original channel columns).
        anomaly_scores : np.ndarray, shape (n_samples,)
            Normalised anomaly scores [0, 1].
        failure_probs : np.ndarray, shape (n_samples,)
            Failure probabilities [0, 1].
        smooth : bool
            Apply EMA smoothing to output scores.

        Returns
        -------
        dict : subsystem_name → np.ndarray of health scores (0–100)
        """
        n = len(df)
        anomaly_scores = np.asarray(anomaly_scores)[:n]
        failure_probs  = np.asarray(failure_probs)[:n]
        trend_pen      = self._trend_penalty(anomaly_scores)

        scores: Dict[str, np.ndarray] = {}

        for subsystem in self.subsystems:
            violation = self.range_checker.per_subsystem_violation(df, subsystem).values[:n]

            raw = (
                100
                - 40 * anomaly_scores
                - 30 * failure_probs
                - 20 * violation
                - 10 * trend_pen
            )
            raw = np.clip(raw, 0, 100)

            if smooth:
                raw = self._ema_smooth(raw)

            scores[subsystem] = raw

        return scores

    def compute_overall_score(
        self, subsystem_scores: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """
        Weighted average of subsystem scores.

        Returns
        -------
        np.ndarray : overall spacecraft health score (0–100)
        """
        n = len(next(iter(subsystem_scores.values())))
        overall = np.zeros(n)
        total_w = 0.0
        for sys, w in SUBSYSTEM_WEIGHTS.items():
            if sys in subsystem_scores:
                overall += w * subsystem_scores[sys]
                total_w += w
        return np.clip(overall / (total_w + 1e-9), 0, 100)

    def current_status(
        self,
        subsystem_scores: Dict[str, np.ndarray],
        overall_score: np.ndarray,
        last_n: int = 10,
    ) -> pd.DataFrame:
        """
        Return current health status (averaged over last N samples).

        Returns
        -------
        pd.DataFrame with: subsystem, score, label, weight
        """
        rows = []
        for sys in self.subsystems:
            if sys in subsystem_scores:
                sc = float(np.mean(subsystem_scores[sys][-last_n:]))
                rows.append({
                    "subsystem": sys.capitalize(),
                    "score":     round(sc, 1),
                    "label":     score_label(sc),
                    "weight":    SUBSYSTEM_WEIGHTS[sys],
                })

        overall = float(np.mean(overall_score[-last_n:]))
        rows.append({
            "subsystem": "⚡ SPACECRAFT",
            "score":     round(overall, 1),
            "label":     score_label(overall),
            "weight":    1.0,
        })
        return pd.DataFrame(rows)

    def score_history_df(
        self,
        timestamps: pd.Series,
        subsystem_scores: Dict[str, np.ndarray],
        overall_score: np.ndarray,
    ) -> pd.DataFrame:
        """
        Return health score time series as a tidy DataFrame.
        """
        n = len(timestamps)
        data = {"timestamp": timestamps.values[:n]}
        for sys, arr in subsystem_scores.items():
            data[f"health_{sys}"] = arr[:n]
        data["health_overall"] = overall_score[:n]
        return pd.DataFrame(data)


# ──────────────────────────────────────────────
# Convenience function
# ──────────────────────────────────────────────

def compute_health_scores(
    df: pd.DataFrame,
    metadata: pd.DataFrame,
    anomaly_scores: np.ndarray,
    failure_probs: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, pd.DataFrame]:
    """
    Compute health scores for all subsystems and overall spacecraft.

    Returns
    -------
    subsystem_scores : dict
    overall_score    : np.ndarray
    status_df        : pd.DataFrame (current status snapshot)
    """
    engine = HealthScoreEngine(metadata)
    sub_scores  = engine.compute_subsystem_scores(df, anomaly_scores, failure_probs)
    overall_sc  = engine.compute_overall_score(sub_scores)
    status_df   = engine.current_status(sub_scores, overall_sc)
    return sub_scores, overall_sc, status_df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from src.telemetry_generator import generate_telemetry

    df, meta, _ = generate_telemetry(n_samples=300)
    n = len(df)
    fake_anomaly = np.random.rand(n) * 0.3
    fake_fail    = np.random.rand(n) * 0.2

    sub_sc, overall, status = compute_health_scores(df, meta, fake_anomaly, fake_fail)
    print(status.to_string(index=False))
