"""
telemetry_generator.py
======================
Synthetic satellite telemetry data generator.

Simulates multivariate time-series telemetry for 6 satellite subsystems
with realistic noise profiles and injected fault scenarios.

Subsystems: Power, Thermal, ADCS, Communication, Payload, Propulsion
Fault Types: Gradual Drift, Spike, Step Change
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("TelemetryGenerator")


@dataclass
class SubsystemConfig:
    """Configuration for a single satellite subsystem."""
    name: str
    channels: List[str]
    nominal_ranges: Dict[str, Tuple[float, float]]
    noise_std: Dict[str, float]
    units: Dict[str, str]


@dataclass
class FaultEvent:
    """Defines a fault injection event."""
    subsystem: str
    channel: str
    fault_type: str          # 'drift', 'spike', 'step'
    start_idx: int
    duration: int            # samples
    magnitude: float         # multiplier or absolute delta
    label: int = 1           # 1=degraded, 2=critical


# ──────────────────────────────────────────────
# Subsystem Configurations
# ──────────────────────────────────────────────

SUBSYSTEM_CONFIGS: List[SubsystemConfig] = [
    SubsystemConfig(
        name="power",
        channels=["battery_voltage", "solar_current", "power_consumption"],
        nominal_ranges={
            "battery_voltage":   (27.0, 29.0),
            "solar_current":     (4.5, 5.5),
            "power_consumption": (80.0, 120.0),
        },
        noise_std={
            "battery_voltage":   0.05,
            "solar_current":     0.08,
            "power_consumption": 1.5,
        },
        units={
            "battery_voltage":   "V",
            "solar_current":     "A",
            "power_consumption": "W",
        },
    ),
    SubsystemConfig(
        name="thermal",
        channels=["internal_temp", "radiator_temp", "heater_duty"],
        nominal_ranges={
            "internal_temp":  (18.0, 25.0),
            "radiator_temp":  (-10.0, 5.0),
            "heater_duty":    (0.0, 40.0),
        },
        noise_std={
            "internal_temp":  0.3,
            "radiator_temp":  0.5,
            "heater_duty":    1.0,
        },
        units={
            "internal_temp":  "°C",
            "radiator_temp":  "°C",
            "heater_duty":    "%",
        },
    ),
    SubsystemConfig(
        name="adcs",
        channels=["attitude_error", "reaction_wheel_rpm", "magnetometer"],
        nominal_ranges={
            "attitude_error":     (0.0, 0.5),
            "reaction_wheel_rpm": (1000.0, 3000.0),
            "magnetometer":       (24.0, 26.0),
        },
        noise_std={
            "attitude_error":     0.02,
            "reaction_wheel_rpm": 20.0,
            "magnetometer":       0.1,
        },
        units={
            "attitude_error":     "deg",
            "reaction_wheel_rpm": "RPM",
            "magnetometer":       "µT",
        },
    ),
    SubsystemConfig(
        name="communication",
        channels=["signal_strength", "bit_error_rate", "data_throughput"],
        nominal_ranges={
            "signal_strength":  (-85.0, -60.0),
            "bit_error_rate":   (0.0, 0.001),
            "data_throughput":  (8.0, 12.0),
        },
        noise_std={
            "signal_strength":  1.0,
            "bit_error_rate":   0.00005,
            "data_throughput":  0.2,
        },
        units={
            "signal_strength":  "dBm",
            "bit_error_rate":   "BER",
            "data_throughput":  "Mbps",
        },
    ),
    SubsystemConfig(
        name="payload",
        channels=["instrument_voltage", "detector_temp", "data_quality"],
        nominal_ranges={
            "instrument_voltage": (4.8, 5.2),
            "detector_temp":      (-20.0, -15.0),
            "data_quality":       (90.0, 100.0),
        },
        noise_std={
            "instrument_voltage": 0.02,
            "detector_temp":      0.2,
            "data_quality":       0.5,
        },
        units={
            "instrument_voltage": "V",
            "detector_temp":      "°C",
            "data_quality":       "%",
        },
    ),
    SubsystemConfig(
        name="propulsion",
        channels=["tank_pressure", "thruster_temp", "fuel_flow"],
        nominal_ranges={
            "tank_pressure":  (150.0, 180.0),
            "thruster_temp":  (20.0, 35.0),
            "fuel_flow":      (0.0, 2.0),
        },
        noise_std={
            "tank_pressure":  0.5,
            "thruster_temp":  0.4,
            "fuel_flow":      0.05,
        },
        units={
            "tank_pressure":  "bar",
            "thruster_temp":  "°C",
            "fuel_flow":      "g/s",
        },
    ),
]


class TelemetryGenerator:
    """
    Generates synthetic satellite telemetry with realistic noise and fault injection.

    Parameters
    ----------
    n_samples : int
        Number of time steps to generate.
    sample_rate_sec : int
        Sampling interval in seconds (default: 10s → 6 samples/min).
    seed : int
        Random seed for reproducibility.
    fault_density : float
        Fraction of time series affected by faults (0.0–1.0).
    """

    def __init__(
        self,
        n_samples: int = 2000,
        sample_rate_sec: int = 10,
        seed: int = 42,
        fault_density: float = 0.15,
    ):
        self.n_samples = n_samples
        self.sample_rate_sec = sample_rate_sec
        self.rng = np.random.default_rng(seed)
        self.fault_density = fault_density
        self.fault_events: List[FaultEvent] = []
        self.label_array: np.ndarray = np.zeros(n_samples, dtype=int)

        logger.info(
            f"TelemetryGenerator initialized | n_samples={n_samples} | "
            f"sample_rate={sample_rate_sec}s | fault_density={fault_density}"
        )

    # ──────────────────────────────────────────
    # Core generation
    # ──────────────────────────────────────────

    def _generate_nominal_channel(
        self,
        lo: float,
        hi: float,
        noise_std: float,
        trend: float = 0.0,
        periodicity: Optional[Tuple[float, float]] = None,
    ) -> np.ndarray:
        """Generate a single nominal telemetry channel."""
        mid = (lo + hi) / 2.0
        t = np.arange(self.n_samples)

        # Base signal: slight random walk around midpoint
        base = np.full(self.n_samples, mid)
        base += np.cumsum(self.rng.normal(0, noise_std * 0.1, self.n_samples))
        base = np.clip(base, lo - (hi - lo) * 0.05, hi + (hi - lo) * 0.05)

        # Add measurement noise
        noise = self.rng.normal(0, noise_std, self.n_samples)

        # Optional sinusoidal periodicity (orbital period effects)
        period_signal = 0.0
        if periodicity:
            amp, period_samples = periodicity
            period_signal = amp * np.sin(2 * np.pi * t / period_samples)

        # Linear trend
        trend_signal = trend * t / self.n_samples

        return base + noise + period_signal + trend_signal

    def _inject_drift(
        self, signal: np.ndarray, start: int, duration: int, magnitude: float
    ) -> np.ndarray:
        """Inject a gradual drift fault."""
        end = min(start + duration, self.n_samples)
        ramp = np.linspace(0, magnitude, end - start)
        signal[start:end] += ramp
        return signal

    def _inject_spike(
        self, signal: np.ndarray, start: int, duration: int, magnitude: float
    ) -> np.ndarray:
        """Inject a transient spike fault."""
        end = min(start + duration, self.n_samples)
        spike = np.zeros(self.n_samples)
        spike_shape = magnitude * np.exp(-np.linspace(0, 5, end - start))
        spike[start:end] = spike_shape
        return signal + spike

    def _inject_step(
        self, signal: np.ndarray, start: int, duration: int, magnitude: float
    ) -> np.ndarray:
        """Inject a step-change fault."""
        end = min(start + duration, self.n_samples)
        signal[start:end] += magnitude
        return signal

    def _apply_fault(
        self, signal: np.ndarray, fault: FaultEvent
    ) -> np.ndarray:
        """Dispatch fault injection and update label array."""
        s, e = fault.start_idx, min(fault.start_idx + fault.duration, self.n_samples)
        self.label_array[s:e] = np.maximum(self.label_array[s:e], fault.label)

        if fault.fault_type == "drift":
            return self._inject_drift(signal, fault.start_idx, fault.duration, fault.magnitude)
        elif fault.fault_type == "spike":
            return self._inject_spike(signal, fault.start_idx, fault.duration, fault.magnitude)
        elif fault.fault_type == "step":
            return self._inject_step(signal, fault.start_idx, fault.duration, fault.magnitude)
        return signal

    def _generate_faults(self) -> List[FaultEvent]:
        """Randomly generate fault events across subsystems."""
        fault_types = ["drift", "spike", "step"]
        fault_labels = {"drift": 1, "spike": 2, "step": 2}
        faults = []

        n_faults = max(3, int(self.fault_density * self.n_samples / 100))

        for _ in range(n_faults):
            sys_cfg = self.rng.choice(SUBSYSTEM_CONFIGS)
            channel = self.rng.choice(sys_cfg.channels)
            lo, hi = sys_cfg.nominal_ranges[channel]
            spread = hi - lo

            fault_type = str(self.rng.choice(fault_types))
            max_start = max(51, self.n_samples - 50)
            min_start = min(50, max_start - 1)
            start = int(self.rng.integers(min_start, max_start))
            max_dur = max(31, min(150, self.n_samples // 4))
            duration = int(self.rng.integers(min(30, max_dur - 1), max_dur))
            magnitude = float(self.rng.uniform(0.5, 2.5) * spread)

            faults.append(FaultEvent(
                subsystem=sys_cfg.name,
                channel=channel,
                fault_type=fault_type,
                start_idx=start,
                duration=duration,
                magnitude=magnitude,
                label=fault_labels[fault_type],
            ))

        self.fault_events = faults
        logger.info(f"Generated {len(faults)} fault events")
        return faults

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def generate(self) -> pd.DataFrame:
        """
        Generate full telemetry dataset.

        Returns
        -------
        pd.DataFrame
            MultiIndex columns: (subsystem, channel).
            Plus 'timestamp' and 'label' columns.
        """
        logger.info("Starting telemetry generation...")
        faults = self._generate_faults()

        # Build fault lookup: (subsystem, channel) → list of FaultEvent
        fault_map: Dict[Tuple[str, str], List[FaultEvent]] = {}
        for f in faults:
            key = (f.subsystem, f.channel)
            fault_map.setdefault(key, []).append(f)

        records: Dict[str, np.ndarray] = {}

        for sys_cfg in SUBSYSTEM_CONFIGS:
            # Orbital period for this subsystem (~90-min LEO orbit in samples)
            orbit_samples = int(5400 / self.sample_rate_sec)

            for channel in sys_cfg.channels:
                lo, hi = sys_cfg.nominal_ranges[channel]
                noise = sys_cfg.noise_std[channel]

                signal = self._generate_nominal_channel(
                    lo=lo, hi=hi, noise_std=noise,
                    periodicity=(noise * 2, orbit_samples),
                )

                # Apply any faults for this channel
                for fault in fault_map.get((sys_cfg.name, channel), []):
                    signal = self._apply_fault(signal, fault)

                col_name = f"{sys_cfg.name}__{channel}"
                records[col_name] = signal

        # Timestamps
        start_time = pd.Timestamp("2024-01-01 00:00:00")
        timestamps = pd.date_range(
            start=start_time,
            periods=self.n_samples,
            freq=f"{self.sample_rate_sec}s",
        )

        df = pd.DataFrame(records)
        df.insert(0, "timestamp", timestamps)
        df["label"] = self.label_array

        logger.info(
            f"Telemetry generated | shape={df.shape} | "
            f"fault_samples={int(self.label_array.sum())} | "
            f"fault_rate={self.label_array.mean():.2%}"
        )
        return df

    def get_column_metadata(self) -> pd.DataFrame:
        """Return metadata table for all telemetry channels."""
        rows = []
        for sys_cfg in SUBSYSTEM_CONFIGS:
            for ch in sys_cfg.channels:
                lo, hi = sys_cfg.nominal_ranges[ch]
                rows.append({
                    "subsystem": sys_cfg.name,
                    "channel": ch,
                    "column": f"{sys_cfg.name}__{ch}",
                    "unit": sys_cfg.units[ch],
                    "nominal_low": lo,
                    "nominal_high": hi,
                    "noise_std": sys_cfg.noise_std[ch],
                })
        return pd.DataFrame(rows)

    def get_fault_summary(self) -> pd.DataFrame:
        """Return a summary DataFrame of injected fault events."""
        if not self.fault_events:
            return pd.DataFrame()
        return pd.DataFrame([
            {
                "subsystem": f.subsystem,
                "channel": f.channel,
                "fault_type": f.fault_type,
                "start_idx": f.start_idx,
                "duration": f.duration,
                "magnitude": round(f.magnitude, 4),
                "severity": "degraded" if f.label == 1 else "critical",
            }
            for f in self.fault_events
        ])


# ──────────────────────────────────────────────
# Module-level convenience function
# ──────────────────────────────────────────────

def generate_telemetry(
    n_samples: int = 2000,
    sample_rate_sec: int = 10,
    seed: int = 42,
    fault_density: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    High-level function to generate satellite telemetry.

    Returns
    -------
    df : pd.DataFrame
        Full telemetry dataset with labels.
    metadata : pd.DataFrame
        Channel metadata (units, nominal ranges).
    fault_summary : pd.DataFrame
        Injected fault event log.
    """
    gen = TelemetryGenerator(n_samples, sample_rate_sec, seed, fault_density)
    df = gen.generate()
    metadata = gen.get_column_metadata()
    fault_summary = gen.get_fault_summary()
    return df, metadata, fault_summary


if __name__ == "__main__":
    df, meta, faults = generate_telemetry(n_samples=500)
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"\nFault events:\n{faults}")
