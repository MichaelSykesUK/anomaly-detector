from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class IntervalConfig:
    trigger_threshold: float
    clear_threshold: float
    clear_patience: int = 1
    min_event_samples: int = 1
    merge_gap_samples: int = 0


@dataclass
class _Interval:
    start: pd.Timestamp
    end: pd.Timestamp
    score: float
    start_idx: int
    end_idx: int
    payload: dict[str, Any] | None = None


class IntervalTracker:
    """Track interval detections with hysteresis, patience, and merging."""

    def __init__(self, config: IntervalConfig) -> None:
        if config.clear_patience < 1:
            raise ValueError("clear_patience must be >= 1")
        if config.min_event_samples < 1:
            raise ValueError("min_event_samples must be >= 1")
        if config.merge_gap_samples < 0:
            raise ValueError("merge_gap_samples must be >= 0")
        self.config = config
        self._intervals: list[_Interval] = []
        self._reset_event()

    def _reset_event(self) -> None:
        self._in_event = False
        self._start_ts: pd.Timestamp | None = None
        self._start_idx: int | None = None
        self._last_active_ts: pd.Timestamp | None = None
        self._last_active_idx: int | None = None
        self._max_score = 0.0
        self._active_samples = 0
        self._below_count = 0
        self._payload: dict[str, Any] | None = None

    def update(
        self,
        ts: pd.Timestamp,
        score: float,
        *,
        idx: int,
        start_payload: dict[str, Any] | None = None,
    ) -> None:
        if not self._in_event:
            if score >= self.config.trigger_threshold:
                self._in_event = True
                self._start_ts = ts
                self._start_idx = idx
                self._last_active_ts = ts
                self._last_active_idx = idx
                self._max_score = float(score)
                self._active_samples = 1
                self._below_count = 0
                self._payload = start_payload
            return

        if score >= self.config.clear_threshold:
            self._last_active_ts = ts
            self._last_active_idx = idx
            self._max_score = max(self._max_score, float(score))
            self._active_samples += 1
            self._below_count = 0
        else:
            self._below_count += 1
            if self._below_count >= self.config.clear_patience:
                self._finalize_event()

    def finalize(self) -> list[dict[str, Any]]:
        if self._in_event:
            self._finalize_event()
        return [self._serialize(interval) for interval in self._intervals]

    def _finalize_event(self) -> None:
        if (
            self._start_ts is None
            or self._last_active_ts is None
            or self._start_idx is None
            or self._last_active_idx is None
        ):
            self._reset_event()
            return

        if self._active_samples < self.config.min_event_samples:
            self._reset_event()
            return

        interval = _Interval(
            start=self._start_ts,
            end=self._last_active_ts,
            score=self._max_score,
            start_idx=self._start_idx,
            end_idx=self._last_active_idx,
            payload=self._payload,
        )
        self._merge_or_append(interval)
        self._reset_event()

    def _merge_or_append(self, interval: _Interval) -> None:
        if not self._intervals or self.config.merge_gap_samples <= 0:
            self._intervals.append(interval)
            return

        last = self._intervals[-1]
        gap = interval.start_idx - last.end_idx - 1
        if gap <= self.config.merge_gap_samples:
            merged = _Interval(
                start=last.start,
                end=interval.end,
                score=max(last.score, interval.score),
                start_idx=last.start_idx,
                end_idx=interval.end_idx,
                payload=last.payload,
            )
            self._intervals[-1] = merged
        else:
            self._intervals.append(interval)

    @staticmethod
    def _serialize(interval: _Interval) -> dict[str, Any]:
        payload = interval.payload or {}
        return {
            "start": interval.start,
            "end": interval.end,
            "score": interval.score,
            **payload,
        }
