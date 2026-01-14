from __future__ import annotations

from collections import deque
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from anomaly_detector.detectors.intervals import IntervalConfig, IntervalTracker


class RollingZScoreDetector:
    """Rolling z-score detector for streaming telemetry."""

    def __init__(
        self,
        *,
        channels: Iterable[str] = ("vibration", "rpm", "actuation"),
        window: int = 60,
        min_periods: int = 15,
        combine: str = "max",
        phase_aware: bool = False,
        phase_column: str = "phase",
    ) -> None:
        if window <= 1:
            raise ValueError("window must be greater than 1")
        if min_periods < 1:
            raise ValueError("min_periods must be positive")
        if combine not in {"max", "mean"}:
            raise ValueError("combine must be 'max' or 'mean'")
        self.channels = tuple(channels)
        self.window = window
        self.min_periods = min_periods
        self.combine = combine
        self.phase_aware = phase_aware
        self.phase_column = phase_column
        self._history = {ch: deque(maxlen=window) for ch in self.channels}
        self._phase_histories: dict[str, dict[str, deque[float]]] = {}
        self.last_channel_scores: dict[str, float] = {ch: 0.0 for ch in self.channels}

    def update(self, row: Mapping[str, float]) -> float:
        """Update detector with a new row, returning a combined anomaly score."""
        channel_scores: dict[str, float] = {}

        history_map = self._history
        if self.phase_aware:
            phase_raw = row.get(self.phase_column, "unknown")
            if phase_raw is None or pd.isna(phase_raw):
                phase_key = "unknown"
            else:
                phase_key = str(phase_raw)
            if phase_key not in self._phase_histories:
                self._phase_histories[phase_key] = {
                    ch: deque(maxlen=self.window) for ch in self.channels
                }
            history_map = self._phase_histories[phase_key]

        for ch in self.channels:
            value = row.get(ch, np.nan)
            history = history_map[ch]
            if value is None or pd.isna(value):
                channel_scores[ch] = 0.0
                continue

            if len(history) >= self.min_periods:
                mean = float(np.mean(history))
                std = float(np.std(history))
                if std > 1e-6:
                    z = (float(value) - mean) / std
                    channel_scores[ch] = abs(z)
                else:
                    channel_scores[ch] = 0.0
            else:
                channel_scores[ch] = 0.0

            history.append(float(value))

        self.last_channel_scores = channel_scores
        scores = list(channel_scores.values())
        if not scores:
            return 0.0
        if self.combine == "mean":
            return float(np.mean(scores))
        return float(np.max(scores))


def score_dataframe(df: pd.DataFrame, detector: RollingZScoreDetector) -> pd.Series:
    """Score a dataframe sequentially using the detector state."""
    scores = []
    for _, row in df.iterrows():
        scores.append(detector.update(row))
    return pd.Series(scores, index=df.index, name="score")


def scores_to_intervals(
    timestamps: Iterable[pd.Timestamp],
    scores: Iterable[float],
    *,
    trigger_threshold: float,
    clear_threshold: float,
    clear_patience: int = 1,
    min_event_samples: int = 1,
    merge_gap_samples: int = 0,
) -> list[dict[str, object]]:
    """Convert point scores to merged interval detections."""
    tracker = IntervalTracker(
        IntervalConfig(
            trigger_threshold=trigger_threshold,
            clear_threshold=clear_threshold,
            clear_patience=clear_patience,
            min_event_samples=min_event_samples,
            merge_gap_samples=merge_gap_samples,
        )
    )

    for idx, (ts, score) in enumerate(zip(timestamps, scores, strict=False)):
        tracker.update(pd.to_datetime(ts), float(score), idx=idx)

    return tracker.finalize()
