from __future__ import annotations

from typing import Any

import pandas as pd

from anomaly_detector.detectors.intervals import IntervalConfig, IntervalTracker


def _top_channels(channel_scores: dict[str, float], top_k: int = 2) -> list[str]:
    ranked = sorted(channel_scores.items(), key=lambda item: item[1], reverse=True)
    return [name for name, _ in ranked[:top_k]]


def replay_stream(
    df: pd.DataFrame,
    detector: Any,
    *,
    trigger_threshold: float,
    clear_threshold: float,
    clear_patience: int = 1,
    min_event_samples: int = 1,
    merge_gap_samples: int = 0,
    context_window_seconds: float = 10.0,
    detector_name: str = "rolling_zscore",
) -> list[dict[str, Any]]:
    """Replay a dataframe row-by-row and emit alert intervals with context windows."""
    tracker = IntervalTracker(
        IntervalConfig(
            trigger_threshold=trigger_threshold,
            clear_threshold=clear_threshold,
            clear_patience=clear_patience,
            min_event_samples=min_event_samples,
            merge_gap_samples=merge_gap_samples,
        )
    )

    for idx, (_, row) in enumerate(df.iterrows()):
        ts = pd.to_datetime(row["timestamp"])
        score = float(detector.update(row))
        channel_scores = getattr(detector, "last_channel_scores", {})
        payload = {"top_channels": _top_channels(channel_scores)} if channel_scores else {}
        tracker.update(ts, score, idx=idx, start_payload=payload)

    alerts: list[dict[str, Any]] = []
    context_delta = pd.Timedelta(seconds=context_window_seconds)
    for interval in tracker.finalize():
        start_ts = pd.to_datetime(interval["start"])
        end_ts = pd.to_datetime(interval["end"])
        context_end = max(start_ts + context_delta, end_ts)
        payload = {k: v for k, v in interval.items() if k not in {"start", "end", "score"}}
        alerts.append(
            {
                "timestamp": start_ts,
                "detector": detector_name,
                "score": float(interval["score"]),
                "start": start_ts,
                "end": end_ts,
                "context_start": start_ts - context_delta,
                "context_end": context_end,
                "top_channels": payload.get("top_channels", []),
            }
        )

    return alerts
