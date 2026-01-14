from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


PHASES = ("ground", "takeoff", "cruise", "landing")


def generate_telemetry(
    *,
    seconds: int = 600,
    freq_hz: float = 1.0,
    seed: int | None = None,
    time_jitter_seconds: float = 0.0,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Generate synthetic multivariate telemetry and ground-truth intervals."""
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    if freq_hz <= 0:
        raise ValueError("freq_hz must be positive")

    rng = np.random.default_rng(seed)
    n = max(1, int(seconds * freq_hz))
    dt = 1.0 / freq_hz

    if time_jitter_seconds > 0:
        jitter = rng.normal(0.0, time_jitter_seconds, size=n)
        jitter = np.clip(jitter, -0.8 * dt, 0.8 * dt)
    else:
        jitter = np.zeros(n)

    increments = dt + jitter
    increments[increments <= 0] = dt * 0.1
    seconds_offset = np.cumsum(increments) - increments[0]
    timestamps = pd.Timestamp("2024-01-01T00:00:00") + pd.to_timedelta(
        seconds_offset, unit="s"
    )

    phase_edges = [0, int(0.2 * n), int(0.35 * n), int(0.85 * n), n]
    phase = np.empty(n, dtype=object)
    for label, start, end in zip(PHASES, phase_edges[:-1], phase_edges[1:]):
        phase[start:end] = label

    phase_config = {
        "ground": {"rpm": 500, "actuation": 0.1, "temp": 20, "current": 5, "vib": 0.2},
        "takeoff": {"rpm": 3000, "actuation": 0.85, "temp": 30, "current": 18, "vib": 0.5},
        "cruise": {"rpm": 2500, "actuation": 0.55, "temp": 35, "current": 14, "vib": 0.35},
        "landing": {"rpm": 1500, "actuation": 0.35, "temp": 28, "current": 11, "vib": 0.4},
    }

    rpm_base = np.empty(n)
    act_base = np.empty(n)
    temp_base = np.empty(n)
    current_base = np.empty(n)
    vib_base = np.empty(n)

    for label, start, end in zip(PHASES, phase_edges[:-1], phase_edges[1:]):
        cfg = phase_config[label]
        rpm_base[start:end] = cfg["rpm"]
        act_base[start:end] = cfg["actuation"]
        temp_base[start:end] = cfg["temp"]
        current_base[start:end] = cfg["current"]
        vib_base[start:end] = cfg["vib"]

    t = seconds_offset
    rpm = rpm_base + 80 * np.sin(2 * np.pi * 0.03 * t) + rng.normal(0, 25, n)
    actuation = act_base + 0.08 * np.sin(2 * np.pi * 0.07 * t + 0.5) + rng.normal(0, 0.02, n)
    actuation = np.clip(actuation, 0.0, 1.2)

    temp = temp_base + 0.002 * rpm + rng.normal(0, 0.35, n)
    current = current_base + 0.0025 * rpm + 1.6 * actuation + rng.normal(0, 0.4, n)
    vibration = vib_base + 0.0008 * rpm + 0.7 * actuation + rng.normal(0, 0.05, n)

    truth_intervals: list[dict[str, Any]] = []

    def choose_interval(
        start_min_frac: float,
        start_max_frac: float,
        duration_frac: float,
        min_len: int,
    ) -> tuple[int, int]:
        start_min = min(max(int(start_min_frac * n), 0), n - 1)
        start_max = min(max(int(start_max_frac * n), start_min + 1), n)
        start = int(rng.integers(start_min, start_max))
        duration = max(min_len, int(duration_frac * n))
        end = min(n, start + duration)
        if end <= start:
            end = min(n, start + 1)
        return start, end

    def add_interval(label: str, start_idx: int, end_idx: int) -> None:
        truth_intervals.append(
            {
                "start": timestamps[start_idx],
                "end": timestamps[end_idx - 1],
                "label": label,
            }
        )

    # Vibration burst correlated with rpm/actuation
    burst_start, burst_end = choose_interval(0.15, 0.25, 0.04, min_len=5)
    burst_len = burst_end - burst_start
    vibration[burst_start:burst_end] += (
        0.6 + 0.0006 * rpm[burst_start:burst_end] + 0.8 * actuation[burst_start:burst_end]
    )
    rpm[burst_start:burst_end] += rng.normal(160, 40, burst_len)
    actuation[burst_start:burst_end] += rng.normal(0.2, 0.05, burst_len)
    add_interval("vibration_burst", burst_start, burst_end)

    # Sensor dropout (NaNs)
    dropout_start, dropout_end = choose_interval(0.4, 0.5, 0.03, min_len=4)
    vibration[dropout_start:dropout_end] = np.nan
    temp[dropout_start:dropout_end] = np.nan
    add_interval("sensor_dropout", dropout_start, dropout_end)

    # Stuck-at fault
    stuck_start, stuck_end = choose_interval(0.6, 0.7, 0.04, min_len=6)
    stuck_value = actuation[stuck_start - 1] if stuck_start > 0 else actuation[stuck_start]
    actuation[stuck_start:stuck_end] = stuck_value
    add_interval("stuck_at", stuck_start, stuck_end)

    # Gradual bias drift
    drift_start, drift_end = choose_interval(0.75, 0.8, 0.2, min_len=10)
    drift_len = drift_end - drift_start
    drift = np.linspace(0.0, 6.0, drift_len)
    temp[drift_start:drift_end] += drift
    vibration[drift_start:drift_end] += drift * 0.02
    add_interval("bias_drift", drift_start, drift_end)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "phase": phase,
            "vibration": vibration,
            "rpm": rpm,
            "actuation": actuation,
            "temp": temp,
            "current": current,
        }
    )

    return df, truth_intervals
