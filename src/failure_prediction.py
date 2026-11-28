"""
failure_prediction.py
=====================
Satellite failure prediction using supervised ML.

Predicts one of three states:
  0 — Normal operation
  1 — Degraded (early warning)
  2 — Critical failure imminent

Model: Random Forest Classifier with temporal feature engineering.
Supports look-ahead prediction (predict failure N steps in advance).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
)
from typing import Dict, List, Optional, Tuple
import logging
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger("FailurePrediction")

STATE_NAMES = {0: "Normal", 1: "Degraded", 2: "Critical"}


# ──────────────────────────────────────────────
# Label smoothing / look-ahead
# ──────────────────────────────────────────────

def create_lookahead_labels(
    y: np.ndarray,
    lookahead: int = 20,
) -> np.ndarray:
    """
    Create look-ahead labels: if a fault occurs within `lookahead` steps,
    mark the current sample with the worst upcoming label.

    This allows the model to raise an alert *before* the actual failure.

    Parameters
    ----------
    y : np.ndarray
        Original label array.
    lookahead : int
        Number of future steps to look ahead.

    Returns
    -------
    np.ndarray : Modified label array.
    """
    y_new = y.copy()
    for i in range(len(y) - lookahead):
        window = y[i:i + lookahead]
        y_new[i] = max(y_new[i], window.max())
    return y_new


# ──────────────────────────────────────────────
# Failure Predictor
# ──────────────────────────────────────────────

class FailurePredictor:
    """
    Multi-class failure predictor using Random Forest with probability calibration.

    Designed for satellite predictive maintenance — identifies Normal / Degraded /
    Critical states from preprocessed telemetry feature matrices.

    Parameters
    ----------
    n_estimators : int
        Number of trees.
    lookahead : int
        Samples ahead to shift failure labels (predictive horizon).
    class_weight : str or dict
        Class weights for handling imbalanced data ('balanced' recommended).
    random_state : int
    max_depth : int, optional
    """

    def __init__(
        self,
        n_estimators: int = 300,
        lookahead: int = 20,
        class_weight: str = "balanced",
        random_state: int = 42,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 5,
    ):
        self.lookahead = lookahead
        self.random_state = random_state

        base_clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=-1,
            oob_score=True,
        )
        self.model = CalibratedClassifierCV(base_clf, method="isotonic", cv=3)
        self._base_rf = base_clf
        self.classes_: np.ndarray = np.array([0, 1, 2])
        self._fitted = False
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "FailurePredictor":
        """
        Fit the failure prediction model.

        Parameters
        ----------
        X_train : np.ndarray, shape (n_samples, n_features)
        y_train : np.ndarray, shape (n_samples,)
            Integer labels: 0=Normal, 1=Degraded, 2=Critical.
        feature_names : list of str, optional
        """
        logger.info(
            f"Fitting FailurePredictor | X={X_train.shape} | "
            f"lookahead={self.lookahead} | n_estimators={self._base_rf.n_estimators}"
        )

        y_la = create_lookahead_labels(y_train, self.lookahead)
        self.classes_ = np.unique(y_la)

        # Fit calibrated model
        self.model.fit(X_train, y_la)

        # Extract feature importances from base RF
        self._base_rf.fit(X_train, y_la)
        self.feature_importances_ = self._base_rf.feature_importances_
        self.feature_names_ = feature_names or [f"f{i}" for i in range(X_train.shape[1])]

        oob = getattr(self._base_rf, "oob_score_", None)
        logger.info(
            f"Model fitted | OOB score={oob:.4f}" if oob else "Model fitted"
        )
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.

        Returns
        -------
        np.ndarray, shape (n_samples,) with values in {0, 1, 2}
        """
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Returns
        -------
        np.ndarray, shape (n_samples, n_classes)
        Columns: [P(Normal), P(Degraded), P(Critical)]
        """
        return self.model.predict_proba(X)

    def failure_probability(self, X: np.ndarray) -> np.ndarray:
        """
        Combined failure probability = P(Degraded) + P(Critical).

        Returns
        -------
        np.ndarray, shape (n_samples,)
        """
        proba = self.predict_proba(X)
        # Sum all non-normal class probabilities
        normal_idx = list(self.model.classes_).index(0) if 0 in self.model.classes_ else 0
        fail_proba = 1.0 - proba[:, normal_idx]
        return np.clip(fail_proba, 0, 1)

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        print_report: bool = True,
    ) -> Dict[str, object]:
        """
        Evaluate model on test data.

        Returns
        -------
        dict with classification metrics.
        """
        y_pred  = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        y_bin   = (y_test >= 1).astype(int)
        y_pred_bin = (y_pred >= 1).astype(int)

        # Per-class metrics
        report = classification_report(
            y_test, y_pred,
            target_names=[STATE_NAMES.get(c, str(c)) for c in sorted(set(y_test))],
            output_dict=True,
            zero_division=0,
        )

        # AUC-ROC (macro, OvR)
        try:
            classes_present = sorted(set(y_test))
            if len(classes_present) > 1:
                y_binarized = label_binarize(y_test, classes=classes_present)
                if y_proba.shape[1] == len(classes_present):
                    auc = roc_auc_score(
                        y_binarized, y_proba, multi_class="ovr", average="macro"
                    )
                else:
                    auc = float("nan")
            else:
                auc = float("nan")
        except Exception as e:
            logger.warning(f"AUC-ROC computation failed: {e}")
            auc = float("nan")

        cm = confusion_matrix(y_test, y_pred)
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        metrics = {
            "macro_f1":       macro_f1,
            "auc_roc_macro":  float(auc),
            "confusion_matrix": cm,
            "classification_report": report,
            "binary_recall":  float(
                np.sum((y_pred_bin == 1) & (y_bin == 1)) / (np.sum(y_bin == 1) + 1e-9)
            ),
            "binary_precision": float(
                np.sum((y_pred_bin == 1) & (y_bin == 1)) / (np.sum(y_pred_bin == 1) + 1e-9)
            ),
        }

        if print_report:
            logger.info(
                f"\nFailure Prediction Evaluation:\n"
                f"  Macro F1  : {macro_f1:.4f}\n"
                f"  AUC-ROC   : {auc:.4f}\n"
                f"  Bin Recall: {metrics['binary_recall']:.4f}\n"
                f"  Bin Prec  : {metrics['binary_precision']:.4f}"
            )

        return metrics

    def top_features(self, top_n: int = 20) -> pd.DataFrame:
        """
        Return top N most important features.

        Returns
        -------
        pd.DataFrame with columns: feature, importance
        """
        if self.feature_importances_ is None:
            raise RuntimeError("Model not fitted yet.")
        idx = np.argsort(self.feature_importances_)[::-1][:top_n]
        return pd.DataFrame({
            "feature":    [self.feature_names_[i] for i in idx],
            "importance": self.feature_importances_[idx],
        })

    def predict_with_details(
        self, X: np.ndarray
    ) -> pd.DataFrame:
        """
        Full prediction output with probabilities and failure score.

        Returns
        -------
        pd.DataFrame with: predicted_state, p_normal, p_degraded, p_critical, failure_prob
        """
        preds  = self.predict(X)
        probas = self.predict_proba(X)

        classes = list(self.model.classes_)
        p_normal   = probas[:, classes.index(0)] if 0 in classes else np.zeros(len(X))
        p_degraded = probas[:, classes.index(1)] if 1 in classes else np.zeros(len(X))
        p_critical = probas[:, classes.index(2)] if 2 in classes else np.zeros(len(X))

        return pd.DataFrame({
            "predicted_state": [STATE_NAMES.get(p, str(p)) for p in preds],
            "p_normal":        p_normal,
            "p_degraded":      p_degraded,
            "p_critical":      p_critical,
            "failure_prob":    self.failure_probability(X),
        })


# ──────────────────────────────────────────────
# Convenience function
# ──────────────────────────────────────────────

def run_failure_prediction(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: Optional[List[str]] = None,
    lookahead: int = 20,
) -> Tuple[FailurePredictor, Dict[str, object], pd.DataFrame]:
    """
    Full failure prediction pipeline.

    Returns
    -------
    predictor : FailurePredictor
    metrics   : dict
    pred_df   : pd.DataFrame with predictions and probabilities
    """
    predictor = FailurePredictor(n_estimators=200, lookahead=lookahead)
    predictor.fit(X_train, y_train, feature_names=feature_names)
    metrics  = predictor.evaluate(X_test, y_test)
    pred_df  = predictor.predict_with_details(X_test)
    return predictor, metrics, pred_df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "..")
    from src.telemetry_generator import generate_telemetry
    from src.preprocessing import TelemetryPreprocessor

    df, _, _ = generate_telemetry(n_samples=1000)
    prep = TelemetryPreprocessor()
    train_df, test_df, X_train, X_test = prep.fit_transform(df)

    y_train = train_df["label"].values
    y_test  = test_df["label"].values

    predictor, metrics, pred_df = run_failure_prediction(
        X_train, y_train, X_test, y_test,
        feature_names=prep.engineered_cols_,
    )
    print(pred_df.head(10))
    print("Macro F1:", metrics["macro_f1"])
