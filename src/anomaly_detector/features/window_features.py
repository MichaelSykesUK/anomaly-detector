from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = ~np.isnan(a) & ~np.isnan(b)
    if mask.sum() < 2:
        return 0.0
    corr = np.corrcoef(a[mask], b[mask])[0, 1]
    if np.isnan(corr) or np.isinf(corr):
        return 0.0
    return float(corr)


def compute_window_features(
    window: pd.DataFrame,
    channels: Iterable[str],
) -> tuple[np.ndarray, dict[str, float]]:
    channel_list = list(channels)
    data = window[channel_list].to_numpy(dtype=float, copy=False)
    with np.errstate(all="ignore"):
        means = np.nanmean(data, axis=0)
        stds = np.nanstd(data, axis=0)

    features: list[float] = []
    for mean, std in zip(means, stds, strict=False):
        features.append(float(mean) if not np.isnan(mean) else 0.0)
        features.append(float(std) if not np.isnan(std) else 0.0)

    vib_idx = channel_list.index("vibration") if "vibration" in channel_list else None
    rpm_idx = channel_list.index("rpm") if "rpm" in channel_list else None

    if vib_idx is not None:
        vib = data[:, vib_idx]
        vib_rms = np.sqrt(np.nanmean(np.square(vib))) if np.isfinite(vib).any() else 0.0
    else:
        vib_rms = 0.0
    features.append(float(vib_rms))

    if vib_idx is not None and rpm_idx is not None:
        corr = _safe_corr(data[:, vib_idx], data[:, rpm_idx])
    else:
        corr = 0.0
    features.append(float(corr))

    for idx in (vib_idx, rpm_idx):
        if idx is None:
            features.append(0.0)
            continue
        series = data[:, idx]
        diffs = np.diff(series)
        diffs = diffs[~np.isnan(diffs)]
        delta_mean = float(np.mean(np.abs(diffs))) if diffs.size > 0 else 0.0
        features.append(delta_mean)

    feature_array = np.nan_to_num(
        np.asarray(features, dtype=float), nan=0.0, posinf=0.0, neginf=0.0
    )

    channel_scores: dict[str, float] = {}
    if data.shape[0] > 0:
        last = data[-1]
        for idx, ch in enumerate(channel_list):
            if np.isnan(last[idx]) or stds[idx] <= 1e-6 or np.isnan(stds[idx]):
                channel_scores[ch] = 0.0
            else:
                channel_scores[ch] = float(abs(last[idx] - means[idx]) / stds[idx])

    return feature_array, channel_scores


def window_feature_matrix(
    df: pd.DataFrame,
    *,
    window_size: int,
    channels: Iterable[str],
) -> np.ndarray:
    channel_list = list(channels)
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if len(df) < window_size:
        return np.empty((0, 0), dtype=float)

    features: list[np.ndarray] = []
    for end_idx in range(window_size, len(df) + 1):
        window = df.iloc[end_idx - window_size : end_idx][channel_list]
        window_features, _ = compute_window_features(window, channel_list)
        features.append(window_features)

    return np.vstack(features) if features else np.empty((0, 0), dtype=float)
