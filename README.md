"""
preprocessing.py
================
Time-series preprocessing pipeline for satellite telemetry data.

Handles:
- Missing value imputation
- Z-score normalization (per channel, fitted on training set)
- Sliding window feature extraction
- Lag features & rolling statistics
- Train/test splitting with temporal ordering preserved
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import List, Optional, Tuple, Dict
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger("Preprocessing")


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

TELEMETRY_COLS_PREFIX = [
    "power__", "thermal__", "adcs__", "communication__", "payload__", "propulsion__"
]

DEFAULT_WINDOW = 30        # samples for rolling features
DEFAULT_LAG_STEPS = [1, 5, 10, 30]  # lag feature offsets
DEFAULT_TEST_RATIO = 0.25


# ──────────────────────────────────────────────
# Helper utilities
# ──────────────────────────────────────────────

def _get_feature_cols(df: pd.DataFrame) -> List[str]:
    """Return telemetry feature column names (exclude timestamp, label)."""
    return [
        c for c in df.columns
        if c not in ("timestamp", "label")
        and any(c.startswith(p) for p in TELEMETRY_COLS_PREFIX)
    ]


def _temporal_train_test_split(
    df: pd.DataFrame,
    test_ratio: float = DEFAULT_TEST_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split DataFrame by time, keeping order intact.
    No shuffling — preserves temporal causality.
    """
    split_idx = int(len(df) * (1 - test_ratio))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


# ──────────────────────────────────────────────
# Core Preprocessor
# ──────────────────────────────────────────────

class TelemetryPreprocessor:
    """
    Full preprocessing pipeline for satellite telemetry.

    Pipeline steps:
    1. Interpolate missing values
    2. Clip extreme outliers (pre-normalisation)
    3. Compute rolling statistics (mean, std, min, max)
    4. Compute lag features
    5. Compute rate-of-change features
    6. Z-score normalise (fit on train, apply to both)
    7. Drop NaN rows introduced by windowing

    Parameters
    ----------
    window : int
        Rolling window size in samples.
    lag_steps : list of int
        Lag offsets for lag feature engineering.
    test_ratio : float
        Fraction of data held out as test set.
    clip_sigma : float
        Pre-normalisation outlier clipping threshold (in std deviations).
    """

    def __init__(
        self,
        window: int = DEFAULT_WINDOW,
        lag_steps: List[int] = None,
        test_ratio: float = DEFAULT_TEST_RATIO,
        clip_sigma: float = 5.0,
    ):
        self.window = window
        self.lag_steps = lag_steps or DEFAULT_LAG_STEPS
        self.test_ratio = test_ratio
        self.clip_sigma = clip_sigma
        self.scaler = StandardScaler()
        self.feature_cols_: List[str] = []
        self.engineered_cols_: List[str] = []
        self._fitted = False

    # ──────────────────────────────────────────
    # Step 1: Imputation
    # ──────────────────────────────────────────

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Linear interpolation then forward/backward fill for edges."""
        feat_cols = _get_feature_cols(df)
        df[feat_cols] = (
            df[feat_cols]
            .interpolate(method="linear", limit_direction="both", axis=0)
            .ffill()
            .bfill()
        )
        missing_after = df[feat_cols].isna().sum().sum()
        if missing_after > 0:
            logger.warning(f"Remaining NaNs after imputation: {missing_after}")
        return df

    # ──────────────────────────────────────────
    # Step 2: Outlier clipping
    # ──────────────────────────────────────────

    def _clip_outliers(self, df: pd.DataFrame, feat_cols: List[str]) -> pd.DataFrame:
        """Clip values beyond clip_sigma standard deviations from median."""
        for col in feat_cols:
            med = df[col].median()
            std = df[col].std() + 1e-9
            lo = med - self.clip_sigma * std
            hi = med + self.clip_sigma * std
            df[col] = df[col].clip(lower=lo, upper=hi)
        return df

    # ──────────────────────────────────────────
    # Step 3: Feature engineering
    # ──────────────────────────────────────────

    def _add_rolling_features(
        self, df: pd.DataFrame, feat_cols: List[str]
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Add rolling mean, std, min, max for each channel."""
        new_cols = []
        for col in feat_cols:
            roll = df[col].rolling(window=self.window, min_periods=1)
            df[f"{col}__roll_mean"] = roll.mean()
            df[f"{col}__roll_std"] = roll.std().fillna(0)
            df[f"{col}__roll_min"] = roll.min()
            df[f"{col}__roll_max"] = roll.max()
            new_cols += [
                f"{col}__roll_mean",
                f"{col}__roll_std",
                f"{col}__roll_min",
                f"{col}__roll_max",
            ]
        return df, new_cols

    def _add_lag_features(
        self, df: pd.DataFrame, feat_cols: List[str]
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Add lagged values for each channel and lag step."""
        new_cols = []
        for col in feat_cols:
            for lag in self.lag_steps:
                col_name = f"{col}__lag{lag}"
                df[col_name] = df[col].shift(lag)
                new_cols.append(col_name)
        return df, new_cols

    def _add_roc_features(
        self, df: pd.DataFrame, feat_cols: List[str]
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Add rate-of-change (first difference) features."""
        new_cols = []
        for col in feat_cols:
            col_name = f"{col}__roc"
            df[col_name] = df[col].diff().fillna(0)
            new_cols.append(col_name)
        return df, new_cols

    def _add_zscore_features(
        self, df: pd.DataFrame, feat_cols: List[str],
        window: int = None
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Add rolling z-score deviation features."""
        w = window or self.window
        new_cols = []
        for col in feat_cols:
            roll_mean = df[col].rolling(w, min_periods=1).mean()
            roll_std  = df[col].rolling(w, min_periods=1).std().fillna(1) + 1e-9
            col_name  = f"{col}__zscore"
            df[col_name] = (df[col] - roll_mean) / roll_std
            new_cols.append(col_name)
        return df, new_cols

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Fit preprocessor on training portion and transform both splits.

        Returns
        -------
        train_df, test_df : pd.DataFrame
            Preprocessed training and test DataFrames (labels retained).
        X_train, X_test : np.ndarray
            Scaled feature matrices ready for model input.
        """
        logger.info("Preprocessing pipeline started...")

        # Split first (preserves temporal order)
        train_raw, test_raw = _temporal_train_test_split(df, self.test_ratio)

        # Process each split
        train_proc = self._process(train_raw, fit_scaler=True)
        test_proc  = self._process(test_raw,  fit_scaler=False)

        # Drop NaN rows (from lags / rolling at edges)
        train_proc = train_proc.dropna().reset_index(drop=True)
        test_proc  = test_proc.dropna().reset_index(drop=True)

        all_eng_cols = self.engineered_cols_
        X_train = train_proc[all_eng_cols].values
        X_test  = test_proc[all_eng_cols].values

        logger.info(
            f"Preprocessing done | "
            f"train={X_train.shape} | test={X_test.shape} | "
            f"features={len(all_eng_cols)}"
        )
        self._fitted = True
        return train_proc, test_proc, X_train, X_test

    def _process(self, df: pd.DataFrame, fit_scaler: bool) -> pd.DataFrame:
        """Internal pipeline: impute → clip → engineer → scale."""
        df = df.copy()
        df = self._impute(df)

        base_feat_cols = _get_feature_cols(df)
        df = self._clip_outliers(df, base_feat_cols)

        # Feature engineering
        df, roll_cols = self._add_rolling_features(df, base_feat_cols)
        df, lag_cols  = self._add_lag_features(df, base_feat_cols)
        df, roc_cols  = self._add_roc_features(df, base_feat_cols)
        df, zsc_cols  = self._add_zscore_features(df, base_feat_cols)

        all_feat_cols = base_feat_cols + roll_cols + lag_cols + roc_cols + zsc_cols

        if fit_scaler:
            self.engineered_cols_ = all_feat_cols
            df[all_feat_cols] = self.scaler.fit_transform(df[all_feat_cols].fillna(0))
        else:
            df[all_feat_cols] = self.scaler.transform(df[all_feat_cols].fillna(0))

        return df

    def transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Transform new data using fitted scaler (inference time).

        Returns
        -------
        df_proc : pd.DataFrame
        X : np.ndarray
        """
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fit first. Call fit_transform().")
        df_proc = self._process(df, fit_scaler=False)
        df_proc = df_proc.dropna().reset_index(drop=True)
        X = df_proc[self.engineered_cols_].values
        return df_proc, X

    def get_subsystem_features(self, subsystem: str) -> List[str]:
        """Return engineered feature names for a given subsystem."""
        return [c for c in self.engineered_cols_ if c.startswith(f"{subsystem}__")]

    @property
    def n_features(self) -> int:
        return len(self.engineered_cols_)

    def feature_importance_map(self) -> Dict[str, str]:
        """Map engineered feature name → base channel name."""
        mapping = {}
        for col in self.engineered_cols_:
            base = col.split("__")[0] + "__" + col.split("__")[1]
            mapping[col] = base
        return mapping


# ──────────────────────────────────────────────
# Sliding window utility (for sequence models)
# ──────────────────────────────────────────────

def create_sliding_windows(
    X: np.ndarray,
    y: np.ndarray,
    window_size: int = 30,
    stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert flat feature matrix to 3D sliding windows.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    y : np.ndarray, shape (n_samples,)
    window_size : int
    stride : int

    Returns
    -------
    X_windows : np.ndarray, shape (n_windows, window_size, n_features)
    y_windows : np.ndarray, shape (n_windows,)  — label of last step in window
    """
    n_samples, n_features = X.shape
    indices = range(0, n_samples - window_size, stride)

    X_windows = np.array([X[i:i + window_size] for i in indices])
    y_windows = np.array([y[i + window_size - 1] for i in indices])

    return X_windows, y_windows


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from src.telemetry_generator import generate_telemetry

    df, meta, _ = generate_telemetry(n_samples=600)
    preprocessor = TelemetryPreprocessor(window=20, lag_steps=[1, 5, 10])
    train_df, test_df, X_train, X_test = preprocessor.fit_transform(df)
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Features: {preprocessor.n_features}")
