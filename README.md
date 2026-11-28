# SatHealth-AI

Satellite health monitoring on synthetic telemetry: preprocessing, anomaly detection, health scoring, failure prediction and alerts.

## Contents
Layout: `src/` modules, `scripts/run_health_monitoring.py`, `tests/`, `data/`, `results/`.
`telemetry_generator.py` (synthetic power, thermal, attitude, communication, payload and propulsion channels); `preprocessing.py`; `failure_prediction.py`; `health_score.py`; `alert_system.py`; `visualization.py`; `run_health_monitoring.py`, `main.py`; `test_all_modules.py`; example outputs `health_report.txt`, `fault_events.csv`.

## Run
```
pip install -r requirements.txt
python main.py
python -m pytest
```
60 tests pass.

## Limits
Telemetry is generated, with faults injected by the generator, so detection results say how well the method finds faults it was given, not how it would do on real spacecraft data.

Licence: MIT.
