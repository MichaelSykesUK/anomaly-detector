# Context: anomaly-detector

## Purpose
Portfolio repo demonstrating end-to-end anomaly detection for multivariate telemetry inspired by aerospace/eVTOL flight-test operations.

## Non-goals
- Not flight control, not certified avionics, not claiming DO-178C compliance.
- Advisory monitoring + decision support only.

## Data + scenarios
Synthetic multivariate time-series with regimes (e.g. phases) and injected anomalies:
- vibration bursts correlated with RPM/actuation
- sensor dropout / stuck-at
- gradual bias drift
Ground truth is provided as **event intervals** (start/end timestamps + label).

## Interfaces / outputs
- **Data output**: CSV containing timestamp + channels + optional phase/regime.
- **Truth output**: JSON/CSV with anomaly intervals: `{start, end, label}`.
- **Alerts**: emitted as records containing `{timestamp, detector, score, start, end, label?}` plus a context window reference.

## MVP deliverables
- generator: outputs CSV + truth intervals, supports reproducible seeds
- baseline detector: rolling z-score/EWMA + conversion to predicted intervals
- event-based evaluation: precision/recall/F1 on intervals + alert-rate summary
- streaming replay: sequential scoring, emits alerts with context windows; handles missing data robustly
- CLI via Typer + basic tests + clear README

## CLI commands (MVP)
- `generate-data`
- `run-stream`
- `evaluate`
