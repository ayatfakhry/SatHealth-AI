"""
alert_system.py
===============
Multi-level alert generation and logging for satellite health monitoring.

Alert Levels:
  INFO     — Routine status update, all systems nominal
  CAUTION  — Minor deviation detected, monitoring recommended
  WARNING  — Significant anomaly detected, investigation required
  CRITICAL — Failure imminent or detected, immediate action required

Alerts are written to both the console and a persistent log file.
"""

import os
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger("AlertSystem")

# Score thresholds that trigger level transitions
ALERT_THRESHOLDS = {
    "CRITICAL": 40,
    "WARNING":  60,
    "CAUTION":  75,
    "INFO":     100,
}

ANOMALY_SCORE_THRESHOLDS = {
    "CRITICAL": 0.80,
    "WARNING":  0.60,
    "CAUTION":  0.40,
}

FAILURE_PROB_THRESHOLDS = {
    "CRITICAL": 0.70,
    "WARNING":  0.45,
    "CAUTION":  0.25,
}


# ──────────────────────────────────────────────
# Alert dataclass
# ──────────────────────────────────────────────

@dataclass
class Alert:
    timestamp: datetime
    level: str             # INFO / CAUTION / WARNING / CRITICAL
    subsystem: str
    trigger: str           # what caused the alert
    message: str
    health_score: float
    anomaly_score: float
    failure_prob: float
    sample_idx: int

    def to_dict(self) -> dict:
        return {
            "timestamp":     self.timestamp.isoformat(),
            "level":         self.level,
            "subsystem":     self.subsystem,
            "trigger":       self.trigger,
            "message":       self.message,
            "health_score":  round(self.health_score, 2),
            "anomaly_score": round(self.anomaly_score, 4),
            "failure_prob":  round(self.failure_prob, 4),
            "sample_idx":    self.sample_idx,
        }

    def __str__(self) -> str:
        return (
            f"[{self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"{self.level:8s} | {self.subsystem:14s} | "
            f"Score={self.health_score:5.1f} | "
            f"AnomalyScore={self.anomaly_score:.3f} | "
            f"FailProb={self.failure_prob:.3f} | "
            f"{self.message}"
        )


# ──────────────────────────────────────────────
# Alert Engine
# ──────────────────────────────────────────────

class AlertSystem:
    """
    Generates, stores, and logs satellite health alerts.

    Parameters
    ----------
    log_dir : str
        Directory where alert logs are saved.
    cooldown_samples : int
        Minimum samples between repeated alerts for the same subsystem/level.
    """

    def __init__(
        self,
        log_dir: str = "results",
        cooldown_samples: int = 20,
    ):
        self.log_dir = log_dir
        self.cooldown = cooldown_samples
        self.alerts: List[Alert] = []
        self._last_alert_idx: Dict[Tuple[str, str], int] = {}  # (subsystem, level) → last idx

        os.makedirs(log_dir, exist_ok=True)
        self._log_path = os.path.join(log_dir, "alerts.log")
        self._setup_file_logger()

    def _setup_file_logger(self):
        """Configure file handler for alert logging."""
        fh = logging.FileHandler(self._log_path, mode="w", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fmt = logging.Formatter("%(message)s")
        fh.setFormatter(fmt)
        self._file_logger = logging.getLogger("AlertSystem.File")
        self._file_logger.addHandler(fh)
        self._file_logger.setLevel(logging.DEBUG)
        self._file_logger.propagate = False
        header = (
            "=" * 90 + "\n"
            "  SatHealth AI — Alert Log\n"
            f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            "=" * 90
        )
        self._file_logger.info(header)

    # ──────────────────────────────────────────
    # Level determination
    # ──────────────────────────────────────────

    @staticmethod
    def _determine_level(
        health_score: float,
        anomaly_score: float,
        failure_prob: float,
    ) -> Tuple[str, str]:
        """
        Return (alert_level, trigger_reason) based on current metrics.
        Worst condition dominates.
        """
        # Evaluate each trigger independently
        candidates = []

        # Health score trigger
        if health_score < ALERT_THRESHOLDS["CRITICAL"]:
            candidates.append(("CRITICAL", f"health_score={health_score:.1f} < {ALERT_THRESHOLDS['CRITICAL']}"))
        elif health_score < ALERT_THRESHOLDS["WARNING"]:
            candidates.append(("WARNING", f"health_score={health_score:.1f} < {ALERT_THRESHOLDS['WARNING']}"))
        elif health_score < ALERT_THRESHOLDS["CAUTION"]:
            candidates.append(("CAUTION", f"health_score={health_score:.1f} < {ALERT_THRESHOLDS['CAUTION']}"))

        # Anomaly score trigger
        if anomaly_score >= ANOMALY_SCORE_THRESHOLDS["CRITICAL"]:
            candidates.append(("CRITICAL", f"anomaly_score={anomaly_score:.3f}"))
        elif anomaly_score >= ANOMALY_SCORE_THRESHOLDS["WARNING"]:
            candidates.append(("WARNING", f"anomaly_score={anomaly_score:.3f}"))
        elif anomaly_score >= ANOMALY_SCORE_THRESHOLDS["CAUTION"]:
            candidates.append(("CAUTION", f"anomaly_score={anomaly_score:.3f}"))

        # Failure probability trigger
        if failure_prob >= FAILURE_PROB_THRESHOLDS["CRITICAL"]:
            candidates.append(("CRITICAL", f"failure_prob={failure_prob:.3f}"))
        elif failure_prob >= FAILURE_PROB_THRESHOLDS["WARNING"]:
            candidates.append(("WARNING", f"failure_prob={failure_prob:.3f}"))
        elif failure_prob >= FAILURE_PROB_THRESHOLDS["CAUTION"]:
            candidates.append(("CAUTION", f"failure_prob={failure_prob:.3f}"))

        if not candidates:
            return "INFO", "all_nominal"

        level_order = {"CRITICAL": 3, "WARNING": 2, "CAUTION": 1, "INFO": 0}
        best = max(candidates, key=lambda c: level_order[c[0]])
        return best

    @staticmethod
    def _build_message(
        level: str, subsystem: str, trigger: str,
        health_score: float, failure_prob: float,
    ) -> str:
        """Build human-readable alert message."""
        templates = {
            "CRITICAL": (
                f"⛔ CRITICAL FAULT — {subsystem.upper()} subsystem requires IMMEDIATE attention. "
                f"Health score: {health_score:.1f}/100. Failure probability: {failure_prob:.1%}. "
                f"Trigger: {trigger}."
            ),
            "WARNING": (
                f"⚠️  WARNING — {subsystem.capitalize()} showing significant degradation. "
                f"Health score: {health_score:.1f}/100. Failure probability: {failure_prob:.1%}. "
                f"Trigger: {trigger}."
            ),
            "CAUTION": (
                f"🟡 CAUTION — {subsystem.capitalize()} deviation detected. "
                f"Health score: {health_score:.1f}/100. Monitor closely. Trigger: {trigger}."
            ),
            "INFO": (
                f"✅ INFO — {subsystem.capitalize()} nominal. "
                f"Health score: {health_score:.1f}/100."
            ),
        }
        return templates.get(level, templates["INFO"])

    # ──────────────────────────────────────────
    # Core alert generation
    # ──────────────────────────────────────────

    def _in_cooldown(self, subsystem: str, level: str, idx: int) -> bool:
        """Check if this (subsystem, level) pair is still in cooldown."""
        key = (subsystem, level)
        last = self._last_alert_idx.get(key, -9999)
        return (idx - last) < self.cooldown

    def process_sample(
        self,
        idx: int,
        timestamp: datetime,
        subsystem: str,
        health_score: float,
        anomaly_score: float,
        failure_prob: float,
        force_info: bool = False,
    ) -> Optional[Alert]:
        """
        Evaluate one sample for one subsystem and generate an alert if needed.

        Parameters
        ----------
        idx : int
            Sample index.
        timestamp : datetime
        subsystem : str
        health_score : float
        anomaly_score : float
        failure_prob : float
        force_info : bool
            Force an INFO alert even if all is nominal.

        Returns
        -------
        Alert or None
        """
        level, trigger = self._determine_level(health_score, anomaly_score, failure_prob)

        if level == "INFO" and not force_info:
            return None

        if self._in_cooldown(subsystem, level, idx):
            return None

        message = self._build_message(level, subsystem, trigger, health_score, failure_prob)
        alert = Alert(
            timestamp=timestamp,
            level=level,
            subsystem=subsystem,
            trigger=trigger,
            message=message,
            health_score=health_score,
            anomaly_score=anomaly_score,
            failure_prob=failure_prob,
            sample_idx=idx,
        )

        self.alerts.append(alert)
        self._last_alert_idx[(subsystem, level)] = idx
        self._file_logger.info(str(alert))

        return alert

    def process_full_timeseries(
        self,
        timestamps: pd.Series,
        subsystem_health: Dict[str, np.ndarray],
        anomaly_scores: np.ndarray,
        failure_probs: np.ndarray,
        step: int = 5,
    ) -> pd.DataFrame:
        """
        Process entire monitoring run and generate all alerts.

        Parameters
        ----------
        timestamps : pd.Series
        subsystem_health : dict {subsystem → np.ndarray of scores}
        anomaly_scores : np.ndarray
        failure_probs : np.ndarray
        step : int
            Evaluate every `step` samples (reduces redundant alerts).

        Returns
        -------
        pd.DataFrame of all generated alerts.
        """
        logger.info("Processing telemetry for alert generation...")
        n = min(len(timestamps), len(anomaly_scores), len(failure_probs))

        for i in range(0, n, step):
            ts = pd.Timestamp(timestamps.iloc[i]).to_pydatetime() if hasattr(timestamps.iloc[i], 'to_pydatetime') else timestamps.iloc[i]
            a_sc = float(anomaly_scores[i])
            f_pr = float(failure_probs[i])

            for subsystem, scores in subsystem_health.items():
                if i < len(scores):
                    h_sc = float(scores[i])
                    self.process_sample(i, ts, subsystem, h_sc, a_sc, f_pr)

        logger.info(f"Alert generation complete | Total alerts: {len(self.alerts)}")
        return self.to_dataframe()

    # ──────────────────────────────────────────
    # Output / reporting
    # ──────────────────────────────────────────

    def to_dataframe(self) -> pd.DataFrame:
        """Return all alerts as a DataFrame."""
        if not self.alerts:
            return pd.DataFrame(columns=[
                "timestamp", "level", "subsystem", "trigger",
                "message", "health_score", "anomaly_score", "failure_prob", "sample_idx",
            ])
        return pd.DataFrame([a.to_dict() for a in self.alerts])

    def summary(self) -> pd.DataFrame:
        """Alert count by level and subsystem."""
        df = self.to_dataframe()
        if df.empty:
            return pd.DataFrame()
        return (
            df.groupby(["subsystem", "level"])
            .size()
            .reset_index(name="count")
            .sort_values(["subsystem", "level"])
        )

    def critical_alerts(self) -> List[Alert]:
        return [a for a in self.alerts if a.level == "CRITICAL"]

    def warning_alerts(self) -> List[Alert]:
        return [a for a in self.alerts if a.level == "WARNING"]

    def print_summary(self):
        """Print a formatted summary to console."""
        df = self.to_dataframe()
        if df.empty:
            print("No alerts generated.")
            return

        counts = df["level"].value_counts()
        print("\n" + "=" * 60)
        print("  ALERT SUMMARY")
        print("=" * 60)
        for level in ["CRITICAL", "WARNING", "CAUTION", "INFO"]:
            c = counts.get(level, 0)
            bar = "█" * min(c, 40)
            print(f"  {level:8s}  {bar}  ({c})")
        print("=" * 60)

        # Most recent critical
        crits = self.critical_alerts()
        if crits:
            print(f"\n  Last CRITICAL: {crits[-1].message}")
        print()

    def generate_report(self, output_path: str = None) -> str:
        """
        Generate a full text health report.

        Returns
        -------
        str : report content
        """
        df = self.to_dataframe()
        lines = [
            "=" * 80,
            "  SatHealth AI — System Health Report",
            f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 80,
            "",
            "ALERT STATISTICS",
            "-" * 40,
        ]

        if df.empty:
            lines.append("  No alerts triggered during monitoring period.")
        else:
            counts = df["level"].value_counts()
            for level in ["CRITICAL", "WARNING", "CAUTION", "INFO"]:
                lines.append(f"  {level:10s}: {counts.get(level, 0):4d}")

            lines += ["", "ALERTS BY SUBSYSTEM", "-" * 40]
            summary = self.summary()
            for _, row in summary.iterrows():
                lines.append(f"  {row['subsystem']:16s} | {row['level']:8s} | {row['count']:3d} alerts")

            lines += ["", "RECENT CRITICAL ALERTS", "-" * 40]
            crits = [a for a in self.alerts if a.level == "CRITICAL"][-10:]
            if crits:
                for a in crits:
                    lines.append(f"  {str(a)}")
            else:
                lines.append("  None.")

            lines += ["", "RECENT WARNINGS", "-" * 40]
            warns = [a for a in self.alerts if a.level == "WARNING"][-10:]
            if warns:
                for a in warns:
                    lines.append(f"  {str(a)}")
            else:
                lines.append("  None.")

        lines += ["", "=" * 80, "  END OF REPORT", "=" * 80]
        report = "\n".join(lines)

        path = output_path or os.path.join(self.log_dir, "health_report.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info(f"Health report saved → {path}")

        return report


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    system = AlertSystem(log_dir="/tmp/sathealth_test")
    from datetime import timedelta
    base_ts = datetime(2024, 1, 1)
    for i in range(50):
        ts = base_ts + timedelta(seconds=i * 10)
        system.process_sample(i, ts, "power", health_score=35.0, anomaly_score=0.85, failure_prob=0.75)
        system.process_sample(i, ts, "thermal", health_score=72.0, anomaly_score=0.42, failure_prob=0.20)
    system.print_summary()
    print(system.generate_report())
