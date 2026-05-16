# SatHealth-AI
SatHealth-AI is a Python framework for spacecraft health monitoring using telemetry data. It detects
anomalies, calculates subsystem health scores, predicts failures, and visualizes all results in interactive dashboards.

Key Features:

Real-time anomaly detection in telemetry data.
Subsystem health scoring (Power, Thermal, ADCS, Communication, Payload, Propulsion).
Failure probability prediction.
Visualization dashboards for health trends.
Alert system for detected anomalies.
SatHealth-AI/
├── main.py                    # Run the full system
├── requirements.txt
├── README.md
├── src/                       # Core modules
├── scripts/                   # Run scripts
├── tests/                     # Unit tests
├── data/                      # Sample datasets
└── results/                   # Outputs and visualizations
installition
git clone <your-repo-url>
cd SatHealth-AI
pip install -r requirements.txt
Run the system:

python main.py
# or
python scripts/run_health_monitoring.py
