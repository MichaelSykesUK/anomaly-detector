from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from anomaly_detector.features.window_features import compute_window_features, window_feature_matrix

try:  # pragma: no cover - best effort import
    import joblib
except ImportError:  # pragma: no cover
    joblib = None

import pickle


@dataclass
class IsolationForestBundle:
    model: IsolationForest
    window_size: int
    channels: tuple[str, ...]


class IsolationForestDetector:
    """Streaming Isolation Forest detector with rolling window features."""

    def __init__(
        self,
        bundle: IsolationForestBundle,
        *,
        warmup_windows: int = 1,
        ewma_alpha: float = 0.3,
    ) -> None:
        if warmup_windows < 0:
            raise ValueError("warmup_windows must be >= 0")
        if ewma_alpha < 0 or ewma_alpha > 1:
            raise ValueError("ewma_alpha must be between 0 and 1")
        self.bundle = bundle
        self.channels = bundle.channels
        self.window_size = bundle.window_size
        self._buffer: deque[dict[str, float]] = deque(maxlen=self.window_size)
        self._warmup_windows = warmup_windows
        self._windows_seen = 0
        self._ewma_alpha = ewma_alpha
        self._ewma_score: float | None = None
        self.last_channel_scores: dict[str, float] = {ch: 0.0 for ch in self.channels}

    def update(self, row: dict[str, float] | pd.Series) -> float:
        record = {ch: row.get(ch, np.nan) for ch in self.channels}
        self._buffer.append(record)

        if len(self._buffer) < self.window_size:
            return float("-inf")

        window = pd.DataFrame(list(self._buffer))
        features, channel_scores = compute_window_features(window, self.channels)
        self.last_channel_scores = channel_scores
        anomaly_score = float(-self.bundle.model.decision_function([features])[0])
        self._windows_seen += 1

        if self._ewma_score is None:
            self._ewma_score = anomaly_score
        elif self._ewma_alpha > 0:
            self._ewma_score = (
                self._ewma_alpha * anomaly_score + (1 - self._ewma_alpha) * self._ewma_score
            )
        else:
            self._ewma_score = anomaly_score

        if self._windows_seen <= self._warmup_windows:
            return float("-inf")

        return float(self._ewma_score)


def train_isolation_forest(
    df: pd.DataFrame,
    *,
    window_size: int,
    contamination: float = 0.01,
    channels: Iterable[str] = (
        "vibration",
        "rpm",
        "actuation",
        "temp",
        "current",
    ),
    random_state: int = 42,
) -> IsolationForestBundle:
    feature_matrix = window_feature_matrix(df, window_size=window_size, channels=channels)
    if feature_matrix.size == 0:
        raise ValueError("Not enough data to build feature windows.")

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(feature_matrix)

    return IsolationForestBundle(model=model, window_size=window_size, channels=tuple(channels))


def save_bundle(bundle: IsolationForestBundle, path: Path) -> None:
    if joblib is not None:
        joblib.dump(bundle, path)
        return

    with path.open("wb") as f:
        pickle.dump(bundle, f)


def load_bundle(path: Path) -> IsolationForestBundle:
    if joblib is not None:
        return joblib.load(path)

    with path.open("rb") as f:
        return pickle.load(f)
