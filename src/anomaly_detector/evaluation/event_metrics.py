from __future__ import annotations

from typing import Iterable

import pandas as pd


def interval_iou(
    start_a: pd.Timestamp, end_a: pd.Timestamp, start_b: pd.Timestamp, end_b: pd.Timestamp
) -> float:
    """Compute IoU for two intervals using overlap/union duration in seconds."""
    latest_start = max(start_a, start_b)
    earliest_end = min(end_a, end_b)
    overlap = max((earliest_end - latest_start).total_seconds(), 0.0)
    union = max((max(end_a, end_b) - min(start_a, start_b)).total_seconds(), 0.0)
    if union <= 0:
        return 0.0
    return overlap / union


def _parse_intervals(intervals: Iterable[dict[str, object]]) -> list[dict[str, pd.Timestamp]]:
    parsed: list[dict[str, pd.Timestamp]] = []
    for interval in intervals:
        start = pd.to_datetime(interval["start"])
        end = pd.to_datetime(interval["end"])
        if end < start:
            start, end = end, start
        parsed.append({"start": start, "end": end})
    return parsed


def best_iou_matches(
    truth_intervals: Iterable[dict[str, object]],
    predicted_intervals: Iterable[dict[str, object]],
) -> list[dict[str, object]]:
    truth: list[dict[str, object]] = []
    for interval in truth_intervals:
        start = pd.to_datetime(interval["start"])
        end = pd.to_datetime(interval["end"])
        if end < start:
            start, end = end, start
        truth.append(
            {
                "start": start,
                "end": end,
                "label": interval.get("label"),
            }
        )

    predicted: list[dict[str, object]] = []
    for interval in predicted_intervals:
        start = pd.to_datetime(interval["start"])
        end = pd.to_datetime(interval["end"])
        if end < start:
            start, end = end, start
        predicted.append(
            {
                "start": start,
                "end": end,
                "score": interval.get("score"),
            }
        )

    results: list[dict[str, object]] = []
    for truth_interval in truth:
        best_iou = 0.0
        best_pred: dict[str, object] | None = None
        for pred in predicted:
            iou = interval_iou(
                truth_interval["start"],
                truth_interval["end"],
                pred["start"],
                pred["end"],
            )
            if iou > best_iou:
                best_iou = iou
                best_pred = pred
        results.append(
            {
                "truth_start": truth_interval["start"],
                "truth_end": truth_interval["end"],
                "truth_label": truth_interval.get("label"),
                "pred_start": best_pred["start"] if best_pred else None,
                "pred_end": best_pred["end"] if best_pred else None,
                "pred_score": best_pred.get("score") if best_pred else None,
                "iou": best_iou,
            }
        )

    return results


def event_metrics(
    truth_intervals: Iterable[dict[str, object]],
    predicted_intervals: Iterable[dict[str, object]],
    *,
    iou_threshold: float = 0.1,
) -> dict[str, float | int]:
    """
    Event metrics using IoU-based matching.

    A prediction is a true positive if IoU(pred, truth) >= iou_threshold.
    Each truth interval matches at most one prediction.
    """
    truth = _parse_intervals(truth_intervals)
    predicted = _parse_intervals(predicted_intervals)

    matched_truth: set[int] = set()
    tp = 0
    fp = 0

    for pred in predicted:
        best_iou = 0.0
        best_idx = None
        for idx, truth_interval in enumerate(truth):
            if idx in matched_truth:
                continue
            iou = interval_iou(
                pred["start"], pred["end"], truth_interval["start"], truth_interval["end"]
            )
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx is not None and best_iou >= iou_threshold:
            tp += 1
            matched_truth.add(best_idx)
        else:
            fp += 1

    fn = max(len(truth) - len(matched_truth), 0)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    all_intervals = truth + predicted
    if all_intervals:
        start = min(interval["start"] for interval in all_intervals)
        end = max(interval["end"] for interval in all_intervals)
        total_minutes = max((end - start).total_seconds() / 60.0, 1e-6)
        alerts_per_minute = len(predicted) / total_minutes
    else:
        alerts_per_minute = 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "iou_threshold": iou_threshold,
        "alerts_per_minute": alerts_per_minute,
    }
