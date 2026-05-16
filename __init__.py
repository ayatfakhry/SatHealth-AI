================================================================================
  SatHealth AI — System Health Report
  Generated: 2026-05-16 17:51:25
================================================================================

ALERT STATISTICS
----------------------------------------
  CRITICAL  :    6
  WARNING   :    6
  CAUTION   :   42
  INFO      :    0

ALERTS BY SUBSYSTEM
----------------------------------------
  adcs             | CAUTION  |   7 alerts
  adcs             | CRITICAL |   1 alerts
  adcs             | WARNING  |   1 alerts
  communication    | CAUTION  |   7 alerts
  communication    | CRITICAL |   1 alerts
  communication    | WARNING  |   1 alerts
  payload          | CAUTION  |   7 alerts
  payload          | CRITICAL |   1 alerts
  payload          | WARNING  |   1 alerts
  power            | CAUTION  |   7 alerts
  power            | CRITICAL |   1 alerts
  power            | WARNING  |   1 alerts
  propulsion       | CAUTION  |   7 alerts
  propulsion       | CRITICAL |   1 alerts
  propulsion       | WARNING  |   1 alerts
  thermal          | CAUTION  |   7 alerts
  thermal          | CRITICAL |   1 alerts
  thermal          | WARNING  |   1 alerts

RECENT CRITICAL ALERTS
----------------------------------------
  [2024-01-01 04:10:00] CRITICAL | power          | Score= 46.6 | AnomalyScore=0.965 | FailProb=0.172 | ⛔ CRITICAL FAULT — POWER subsystem requires IMMEDIATE attention. Health score: 46.6/100. Failure probability: 17.2%. Trigger: anomaly_score=0.965.
  [2024-01-01 04:10:00] CRITICAL | thermal        | Score= 46.6 | AnomalyScore=0.965 | FailProb=0.172 | ⛔ CRITICAL FAULT — THERMAL subsystem requires IMMEDIATE attention. Health score: 46.6/100. Failure probability: 17.2%. Trigger: anomaly_score=0.965.
  [2024-01-01 04:10:00] CRITICAL | adcs           | Score= 46.6 | AnomalyScore=0.965 | FailProb=0.172 | ⛔ CRITICAL FAULT — ADCS subsystem requires IMMEDIATE attention. Health score: 46.6/100. Failure probability: 17.2%. Trigger: anomaly_score=0.965.
  [2024-01-01 04:10:00] CRITICAL | communication  | Score= 46.6 | AnomalyScore=0.965 | FailProb=0.172 | ⛔ CRITICAL FAULT — COMMUNICATION subsystem requires IMMEDIATE attention. Health score: 46.6/100. Failure probability: 17.2%. Trigger: anomaly_score=0.965.
  [2024-01-01 04:10:00] CRITICAL | payload        | Score= 46.6 | AnomalyScore=0.965 | FailProb=0.172 | ⛔ CRITICAL FAULT — PAYLOAD subsystem requires IMMEDIATE attention. Health score: 46.6/100. Failure probability: 17.2%. Trigger: anomaly_score=0.965.
  [2024-01-01 04:10:00] CRITICAL | propulsion     | Score= 46.6 | AnomalyScore=0.965 | FailProb=0.172 | ⛔ CRITICAL FAULT — PROPULSION subsystem requires IMMEDIATE attention. Health score: 46.6/100. Failure probability: 17.2%. Trigger: anomaly_score=0.965.

RECENT WARNINGS
----------------------------------------
  [2024-01-01 04:10:30] WARNING  | power          | Score= 54.4 | AnomalyScore=0.668 | FailProb=0.171 | ⚠️  WARNING — Power showing significant degradation. Health score: 54.4/100. Failure probability: 17.1%. Trigger: health_score=54.4 < 60.
  [2024-01-01 04:10:30] WARNING  | thermal        | Score= 54.4 | AnomalyScore=0.668 | FailProb=0.171 | ⚠️  WARNING — Thermal showing significant degradation. Health score: 54.4/100. Failure probability: 17.1%. Trigger: health_score=54.4 < 60.
  [2024-01-01 04:10:30] WARNING  | adcs           | Score= 54.4 | AnomalyScore=0.668 | FailProb=0.171 | ⚠️  WARNING — Adcs showing significant degradation. Health score: 54.4/100. Failure probability: 17.1%. Trigger: health_score=54.4 < 60.
  [2024-01-01 04:10:30] WARNING  | communication  | Score= 54.4 | AnomalyScore=0.668 | FailProb=0.171 | ⚠️  WARNING — Communication showing significant degradation. Health score: 54.4/100. Failure probability: 17.1%. Trigger: health_score=54.4 < 60.
  [2024-01-01 04:10:30] WARNING  | payload        | Score= 54.4 | AnomalyScore=0.668 | FailProb=0.171 | ⚠️  WARNING — Payload showing significant degradation. Health score: 54.4/100. Failure probability: 17.1%. Trigger: health_score=54.4 < 60.
  [2024-01-01 04:10:30] WARNING  | propulsion     | Score= 54.4 | AnomalyScore=0.668 | FailProb=0.171 | ⚠️  WARNING — Propulsion showing significant degradation. Health score: 54.4/100. Failure probability: 17.1%. Trigger: health_score=54.4 < 60.

================================================================================
  END OF REPORT
================================================================================