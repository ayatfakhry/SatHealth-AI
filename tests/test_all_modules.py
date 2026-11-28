"""
test_all_modules.py
===================
Unit tests for all SatHealth AI modules.

Run with:
    python -m pytest tests/ -v
    python -m pytest tests/ -v --tb=short
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

N_SAMPLES = 400
SEED = 99


@pytest.fixture(scope="module")
def raw_telemetry():
    from src.telemetry_generator import generate_telemetry
    df, metadata, faults = generate_telemetry(
        n_samples=N_SAMPLES, seed=SEED, fault_density=0.15
    )
    return df, metadata, faults


@pytest.fixture(scope="module")
def preprocessed(raw_telemetry):
    from src.preprocessing import TelemetryPreprocessor
    df, metadata, _ = raw_telemetry
    prep = TelemetryPreprocessor(window=15, lag_steps=[1, 5], test_ratio=0.25)
    train_df, test_df, X_train, X_test = prep.fit_transform(df)
    return prep, train_df, test_df, X_train, X_test


@pytest.fixture(scope="module")
def anomaly_detector(preprocessed):
    from src.anomaly_detection import HybridAnomalyDetector
    _, _, _, X_train, X_test = preprocessed
    det = HybridAnomalyDetector(contamination=0.10, n_estimators=50)
    det.fit(X_train)
    return det, X_test


@pytest.fixture(scope="module")
def failure_predictor(preprocessed):
    from src.failure_prediction import FailurePredictor
    prep, train_df, test_df, X_train, X_test = preprocessed
    y_train = train_df["label"].values
    pred = FailurePredictor(n_estimators=50, lookahead=10)
    pred.fit(X_train, y_train, feature_names=prep.engineered_cols_)
    return pred, X_test, test_df["label"].values


# ══════════════════════════════════════════════
# MODULE 1: Telemetry Generator
# ══════════════════════════════════════════════

class TestTelemetryGenerator:
    def test_generate_returns_dataframe(self, raw_telemetry):
        df, _, _ = raw_telemetry
        assert isinstance(df, pd.DataFrame)

    def test_correct_number_of_samples(self, raw_telemetry):
        df, _, _ = raw_telemetry
        assert len(df) == N_SAMPLES

    def test_timestamp_column_exists(self, raw_telemetry):
        df, _, _ = raw_telemetry
        assert "timestamp" in df.columns

    def test_label_column_exists(self, raw_telemetry):
        df, _, _ = raw_telemetry
        assert "label" in df.columns

    def test_label_values_valid(self, raw_telemetry):
        df, _, _ = raw_telemetry
        assert set(df["label"].unique()).issubset({0, 1, 2})

    def test_all_subsystems_present(self, raw_telemetry):
        df, _, _ = raw_telemetry
        subsystems = ["power", "thermal", "adcs", "communication", "payload", "propulsion"]
        for sys in subsystems:
            sys_cols = [c for c in df.columns if c.startswith(f"{sys}__")]
            assert len(sys_cols) >= 1, f"Missing columns for subsystem: {sys}"

    def test_no_all_nan_columns(self, raw_telemetry):
        df, _, _ = raw_telemetry
        feat_cols = [c for c in df.columns if c not in ("timestamp", "label")]
        for col in feat_cols:
            assert not df[col].isna().all(), f"Column all-NaN: {col}"

    def test_metadata_has_required_columns(self, raw_telemetry):
        _, metadata, _ = raw_telemetry
        required = ["subsystem", "channel", "column", "nominal_low", "nominal_high"]
        for col in required:
            assert col in metadata.columns

    def test_fault_summary_non_empty(self, raw_telemetry):
        _, _, faults = raw_telemetry
        assert isinstance(faults, pd.DataFrame)
        assert len(faults) > 0

    def test_fault_types_valid(self, raw_telemetry):
        _, _, faults = raw_telemetry
        valid_types = {"drift", "spike", "step"}
        assert set(faults["fault_type"].unique()).issubset(valid_types)

    def test_timestamps_monotonic(self, raw_telemetry):
        df, _, _ = raw_telemetry
        ts = pd.to_datetime(df["timestamp"])
        assert ts.is_monotonic_increasing

    def test_has_fault_samples(self, raw_telemetry):
        df, _, _ = raw_telemetry
        assert (df["label"] > 0).any(), "No fault samples generated"

    def test_fault_rate_in_reasonable_range(self, raw_telemetry):
        df, _, _ = raw_telemetry
        rate = (df["label"] > 0).mean()
        assert 0.01 < rate < 0.80, f"Fault rate out of range: {rate:.2%}"


# ══════════════════════════════════════════════
# MODULE 2: Preprocessing
# ══════════════════════════════════════════════

class TestPreprocessing:
    def test_returns_four_objects(self, preprocessed):
        assert len(preprocessed) == 5  # prep + 4 objects

    def test_x_train_is_2d_array(self, preprocessed):
        _, _, _, X_train, _ = preprocessed
        assert isinstance(X_train, np.ndarray)
        assert X_train.ndim == 2

    def test_x_test_is_2d_array(self, preprocessed):
        _, _, _, _, X_test = preprocessed
        assert isinstance(X_test, np.ndarray)
        assert X_test.ndim == 2

    def test_feature_count_positive(self, preprocessed):
        prep, _, _, _, _ = preprocessed
        assert prep.n_features > 0

    def test_no_nan_in_x_train(self, preprocessed):
        _, _, _, X_train, _ = preprocessed
        assert not np.isnan(X_train).any()

    def test_no_nan_in_x_test(self, preprocessed):
        _, _, _, _, X_test = preprocessed
        assert not np.isnan(X_test).any()

    def test_no_inf_in_x_train(self, preprocessed):
        _, _, _, X_train, _ = preprocessed
        assert not np.isinf(X_train).any()

    def test_train_larger_than_test(self, preprocessed):
        _, _, _, X_train, X_test = preprocessed
        assert len(X_train) > len(X_test)

    def test_same_feature_count_train_test(self, preprocessed):
        _, _, _, X_train, X_test = preprocessed
        assert X_train.shape[1] == X_test.shape[1]

    def test_engineered_cols_list_populated(self, preprocessed):
        prep, _, _, _, _ = preprocessed
        assert len(prep.engineered_cols_) > 0

    def test_transform_method_works(self, preprocessed, raw_telemetry):
        from src.preprocessing import TelemetryPreprocessor
        prep, _, _, _, _ = preprocessed
        df, _, _ = raw_telemetry
        small_df = df.iloc[:50].copy()
        df_proc, X = prep.transform(small_df)
        assert isinstance(X, np.ndarray)
        assert X.ndim == 2

    def test_subsystem_features_filter(self, preprocessed):
        prep, _, _, _, _ = preprocessed
        power_feats = prep.get_subsystem_features("power")
        assert len(power_feats) > 0
        assert all("power" in f for f in power_feats)


# ══════════════════════════════════════════════
# MODULE 3: Anomaly Detection
# ══════════════════════════════════════════════

class TestAnomalyDetection:
    def test_scores_shape(self, anomaly_detector, preprocessed):
        det, X_test = anomaly_detector
        _, _, _, _, X_test_fix = preprocessed
        scores = det.anomaly_scores(X_test_fix)
        assert scores.shape == (len(X_test_fix),)

    def test_scores_in_range(self, anomaly_detector, preprocessed):
        det, _ = anomaly_detector
        _, _, _, _, X_test = preprocessed
        scores = det.anomaly_scores(X_test)
        assert scores.min() >= 0.0
        assert scores.max() <= 1.0

    def test_predict_binary(self, anomaly_detector, preprocessed):
        det, _ = anomaly_detector
        _, _, _, _, X_test = preprocessed
        preds = det.predict(X_test)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_evaluate_returns_dict(self, anomaly_detector, preprocessed):
        det, _ = anomaly_detector
        _, _, test_df, _, X_test = preprocessed
        y_test = test_df["label"].values
        metrics = det.evaluate(X_test, y_test)
        assert isinstance(metrics, dict)
        for key in ["precision", "recall", "f1", "false_alarm_rate", "auc_roc"]:
            assert key in metrics

    def test_metrics_in_valid_range(self, anomaly_detector, preprocessed):
        det, _ = anomaly_detector
        _, _, test_df, _, X_test = preprocessed
        y_test = test_df["label"].values
        metrics = det.evaluate(X_test, y_test)
        for key in ["precision", "recall", "f1"]:
            assert 0.0 <= metrics[key] <= 1.0

    def test_predict_with_scores_returns_four(self, anomaly_detector, preprocessed):
        det, _ = anomaly_detector
        _, _, _, _, X_test = preprocessed
        result = det.predict_with_scores(X_test)
        assert len(result) == 4

    def test_detection_latency_returns_float(self, anomaly_detector, preprocessed):
        det, _ = anomaly_detector
        _, _, test_df, _, X_test = preprocessed
        y_test = test_df["label"].values
        scores = det.anomaly_scores(X_test)
        latency = det.detection_latency(scores, y_test)
        assert isinstance(latency, float)

    def test_z_score_detector(self, preprocessed):
        from src.anomaly_detection import ZScoreDetector
        _, _, _, X_train, X_test = preprocessed
        zs = ZScoreDetector(threshold=3.0)
        zs.fit(X_train)
        scores = zs.score(X_test)
        preds  = zs.predict(X_test)
        assert scores.shape == (len(X_test),)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_isolation_forest_detector(self, preprocessed):
        from src.anomaly_detection import IsolationForestDetector
        _, _, _, X_train, X_test = preprocessed
        ifd = IsolationForestDetector(contamination=0.1, n_estimators=50)
        ifd.fit(X_train)
        scores = ifd.score(X_test)
        preds  = ifd.predict(X_test)
        assert 0.0 <= scores.min() and scores.max() <= 1.0
        assert set(np.unique(preds)).issubset({0, 1})


# ══════════════════════════════════════════════
# MODULE 4: Failure Prediction
# ══════════════════════════════════════════════

class TestFailurePrediction:
    def test_predict_shape(self, failure_predictor):
        pred, X_test, _ = failure_predictor
        preds = pred.predict(X_test)
        assert preds.shape == (len(X_test),)

    def test_predict_proba_shape(self, failure_predictor):
        pred, X_test, _ = failure_predictor
        probas = pred.predict_proba(X_test)
        assert probas.ndim == 2
        assert probas.shape[0] == len(X_test)

    def test_proba_sums_to_one(self, failure_predictor):
        pred, X_test, _ = failure_predictor
        probas = pred.predict_proba(X_test)
        sums = probas.sum(axis=1)
        np.testing.assert_allclose(sums, 1.0, atol=1e-5)

    def test_failure_probability_in_range(self, failure_predictor):
        pred, X_test, _ = failure_predictor
        fp = pred.failure_probability(X_test)
        assert fp.min() >= 0.0
        assert fp.max() <= 1.0

    def test_evaluate_returns_metrics(self, failure_predictor):
        pred, X_test, y_test = failure_predictor
        metrics = pred.evaluate(X_test, y_test, print_report=False)
        assert "macro_f1" in metrics
        assert "confusion_matrix" in metrics

    def test_macro_f1_positive(self, failure_predictor):
        pred, X_test, y_test = failure_predictor
        metrics = pred.evaluate(X_test, y_test, print_report=False)
        assert metrics["macro_f1"] >= 0.0

    def test_top_features_returns_dataframe(self, failure_predictor):
        pred, _, _ = failure_predictor
        df = pred.top_features(10)
        assert isinstance(df, pd.DataFrame)
        assert "feature" in df.columns
        assert "importance" in df.columns
        assert len(df) <= 10

    def test_predict_with_details_columns(self, failure_predictor):
        pred, X_test, _ = failure_predictor
        df = pred.predict_with_details(X_test)
        expected = ["predicted_state", "p_normal", "failure_prob"]
        for col in expected:
            assert col in df.columns

    def test_lookahead_labels(self):
        from src.failure_prediction import create_lookahead_labels
        y = np.array([0, 0, 0, 1, 0, 0, 2, 0, 0, 0])
        y_la = create_lookahead_labels(y, lookahead=3)
        # Samples before fault onset should be elevated
        assert y_la[2] >= 1


# ══════════════════════════════════════════════
# MODULE 5: Health Score
# ══════════════════════════════════════════════

class TestHealthScore:
    def test_compute_health_scores(self, raw_telemetry, preprocessed):
        from src.health_score import compute_health_scores
        df, metadata, _ = raw_telemetry
        n = 100
        a_scores = np.random.rand(n) * 0.3
        f_probs  = np.random.rand(n) * 0.2
        sub, overall, status = compute_health_scores(
            df.iloc[:n].copy(), metadata, a_scores, f_probs
        )
        assert isinstance(sub, dict)
        assert len(sub) == 6
        assert isinstance(overall, np.ndarray)
        assert overall.shape == (n,)

    def test_scores_in_0_100_range(self, raw_telemetry):
        from src.health_score import compute_health_scores
        df, metadata, _ = raw_telemetry
        n = 100
        a_scores = np.random.rand(n) * 0.5
        f_probs  = np.random.rand(n) * 0.3
        sub, overall, _ = compute_health_scores(df.iloc[:n], metadata, a_scores, f_probs)
        for sys, arr in sub.items():
            assert arr.min() >= 0.0, f"{sys} score below 0"
            assert arr.max() <= 100.0, f"{sys} score above 100"
        assert overall.min() >= 0.0
        assert overall.max() <= 100.0

    def test_status_dataframe_structure(self, raw_telemetry):
        from src.health_score import compute_health_scores
        df, metadata, _ = raw_telemetry
        n = 50
        sub, overall, status = compute_health_scores(
            df.iloc[:n], metadata,
            np.zeros(n), np.zeros(n),
        )
        assert "subsystem" in status.columns
        assert "score"     in status.columns
        assert "label"     in status.columns

    def test_nominal_operations_give_high_score(self, raw_telemetry):
        from src.health_score import compute_health_scores
        df, metadata, _ = raw_telemetry
        n = 50
        _, overall, _ = compute_health_scores(
            df.iloc[:n], metadata,
            np.zeros(n), np.zeros(n),
        )
        assert overall.mean() > 50, "Nominal ops should score above 50"

    def test_high_anomaly_reduces_score(self, raw_telemetry):
        from src.health_score import compute_health_scores
        df, metadata, _ = raw_telemetry
        n = 50
        _, overall_low, _  = compute_health_scores(df.iloc[:n], metadata, np.zeros(n),   np.zeros(n))
        _, overall_high, _ = compute_health_scores(df.iloc[:n], metadata, np.ones(n)*0.9, np.ones(n)*0.8)
        assert overall_low.mean() > overall_high.mean()

    def test_score_label_function(self):
        from src.health_score import score_label
        assert "Excellent" in score_label(95)
        assert "Good"      in score_label(80)
        assert "Caution"   in score_label(65)
        assert "Warning"   in score_label(45)
        assert "Critical"  in score_label(20)


# ══════════════════════════════════════════════
# MODULE 6: Alert System
# ══════════════════════════════════════════════

class TestAlertSystem:
    def test_alert_generated_for_critical(self, tmp_path):
        from src.alert_system import AlertSystem
        from datetime import datetime
        sys = AlertSystem(log_dir=str(tmp_path), cooldown_samples=0)
        alert = sys.process_sample(
            idx=0, timestamp=datetime.now(), subsystem="power",
            health_score=20.0, anomaly_score=0.9, failure_prob=0.8,
        )
        assert alert is not None
        assert alert.level == "CRITICAL"

    def test_no_alert_for_nominal(self, tmp_path):
        from src.alert_system import AlertSystem
        from datetime import datetime
        sys = AlertSystem(log_dir=str(tmp_path), cooldown_samples=0)
        alert = sys.process_sample(
            idx=0, timestamp=datetime.now(), subsystem="thermal",
            health_score=92.0, anomaly_score=0.05, failure_prob=0.02,
        )
        assert alert is None

    def test_cooldown_prevents_duplicate(self, tmp_path):
        from src.alert_system import AlertSystem
        from datetime import datetime
        sys = AlertSystem(log_dir=str(tmp_path), cooldown_samples=10)
        for i in range(5):
            sys.process_sample(
                idx=i, timestamp=datetime.now(), subsystem="adcs",
                health_score=25.0, anomaly_score=0.85, failure_prob=0.75,
            )
        assert len(sys.alerts) == 1

    def test_to_dataframe_returns_df(self, tmp_path):
        from src.alert_system import AlertSystem
        from datetime import datetime
        sys = AlertSystem(log_dir=str(tmp_path), cooldown_samples=0)
        sys.process_sample(0, datetime.now(), "power", 30.0, 0.9, 0.8)
        df = sys.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_summary_returns_df(self, tmp_path):
        from src.alert_system import AlertSystem
        from datetime import datetime
        sys = AlertSystem(log_dir=str(tmp_path), cooldown_samples=0)
        for i in range(3):
            sys.process_sample(i * 100, datetime.now(), "power", 30.0, 0.9, 0.8)
        summary = sys.summary()
        assert isinstance(summary, pd.DataFrame)

    def test_generate_report_creates_file(self, tmp_path):
        from src.alert_system import AlertSystem
        from datetime import datetime
        sys = AlertSystem(log_dir=str(tmp_path), cooldown_samples=0)
        sys.process_sample(0, datetime.now(), "thermal", 30.0, 0.85, 0.75)
        report_path = str(tmp_path / "test_report.txt")
        report = sys.generate_report(output_path=report_path)
        assert os.path.exists(report_path)
        assert isinstance(report, str)
        assert len(report) > 0

    def test_alert_fields_populated(self, tmp_path):
        from src.alert_system import AlertSystem
        from datetime import datetime
        sys = AlertSystem(log_dir=str(tmp_path), cooldown_samples=0)
        alert = sys.process_sample(0, datetime.now(), "propulsion", 28.0, 0.88, 0.72)
        assert alert.subsystem == "propulsion"
        assert alert.health_score == pytest.approx(28.0)
        assert alert.anomaly_score == pytest.approx(0.88)

    def test_level_determination_logic(self):
        from src.alert_system import AlertSystem
        level, _ = AlertSystem._determine_level(50.0, 0.3, 0.2)
        assert level in {"CAUTION", "WARNING", "CRITICAL", "INFO"}

        level_crit, _ = AlertSystem._determine_level(20.0, 0.9, 0.8)
        assert level_crit == "CRITICAL"

        level_info, _ = AlertSystem._determine_level(95.0, 0.05, 0.01)
        assert level_info == "INFO"


# ══════════════════════════════════════════════
# MODULE 7: End-to-End Integration
# ══════════════════════════════════════════════

class TestEndToEnd:
    def test_full_pipeline_runs(self, tmp_path):
        """Smoke test: full pipeline runs without errors on small data."""
        from src.telemetry_generator import generate_telemetry
        from src.preprocessing import TelemetryPreprocessor
        from src.anomaly_detection import HybridAnomalyDetector
        from src.failure_prediction import FailurePredictor
        from src.health_score import compute_health_scores
        from src.alert_system import AlertSystem
        from datetime import datetime

        df, metadata, _ = generate_telemetry(n_samples=200, seed=1)
        prep = TelemetryPreprocessor(window=10, lag_steps=[1, 5], test_ratio=0.25)
        train_df, test_df, X_train, X_test = prep.fit_transform(df)

        y_train = train_df["label"].values
        y_test  = test_df["label"].values

        det = HybridAnomalyDetector(contamination=0.1, n_estimators=20)
        det.fit(X_train)
        a_scores = det.anomaly_scores(X_test)

        pred = FailurePredictor(n_estimators=20, lookahead=5)
        pred.fit(X_train, y_train)
        f_probs = pred.failure_probability(X_test)

        n = len(X_test)
        _, overall, status = compute_health_scores(
            df.iloc[-n:].reset_index(drop=True),
            metadata, a_scores, f_probs
        )

        assert overall.shape == (n,)
        assert isinstance(status, pd.DataFrame)

    def test_reproducibility(self):
        """Same seed must produce identical outputs."""
        from src.telemetry_generator import generate_telemetry
        df1, _, _ = generate_telemetry(n_samples=100, seed=7)
        df2, _, _ = generate_telemetry(n_samples=100, seed=7)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_differ(self):
        """Different seeds must produce different data."""
        from src.telemetry_generator import generate_telemetry
        df1, _, _ = generate_telemetry(n_samples=100, seed=1)
        df2, _, _ = generate_telemetry(n_samples=100, seed=2)
        feat_cols = [c for c in df1.columns if c not in ("timestamp", "label")]
        assert not df1[feat_cols].equals(df2[feat_cols])


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
