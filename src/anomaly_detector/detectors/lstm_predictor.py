from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class LSTMMetadata:
    lookback: int
    features: list[str]
    mean: list[float]
    std: list[float]
    hidden_size: int
    num_layers: int
    score_agg: str
    threshold_p99: float


class LSTMPredictorModel(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 32, num_layers: int = 1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


def _metadata_path(model_path: Path) -> Path:
    return Path(f"{model_path}.json")


def _fit_scaler(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(all="ignore"):
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
    std = np.where(std <= 1e-6, 1.0, std)
    mean = np.nan_to_num(mean, nan=0.0)
    std = np.nan_to_num(std, nan=1.0)
    return mean, std


def _scale(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    scaled = (values - mean) / std
    return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)


def _build_sequences(values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    if lookback <= 0:
        raise ValueError("lookback must be positive")
    if values.shape[0] <= lookback:
        return np.empty((0, lookback, values.shape[1])), np.empty((0, values.shape[1]))

    n_samples = values.shape[0] - lookback
    sequences = np.zeros((n_samples, lookback, values.shape[1]), dtype=np.float32)
    targets = np.zeros((n_samples, values.shape[1]), dtype=np.float32)

    for idx in range(n_samples):
        sequences[idx] = values[idx : idx + lookback]
        targets[idx] = values[idx + lookback]

    return sequences, targets


def _score_from_error(error: np.ndarray, agg: str) -> float:
    if error.size == 0:
        return 0.0
    if agg == "max":
        return float(np.max(error))
    if agg == "mean":
        return float(np.mean(error))
    return float(np.linalg.norm(error))


def train_lstm(
    df: pd.DataFrame,
    *,
    lookback: int,
    features: Iterable[str],
    hidden_size: int = 32,
    num_layers: int = 1,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    val_split: float = 0.2,
    seed: int = 42,
    score_agg: str = "l2",
) -> tuple[LSTMPredictorModel, LSTMMetadata, dict[str, float]]:
    if score_agg not in {"l2", "mean", "max"}:
        raise ValueError("score_agg must be one of: l2, mean, max")

    features_list = list(features)
    if not features_list:
        raise ValueError("features must be non-empty")

    missing = [feature for feature in features_list if feature not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    df = df.sort_values("timestamp")
    values = df[features_list].to_numpy(dtype=float, copy=False)
    mean, std = _fit_scaler(values)
    scaled = _scale(values, mean, std)

    sequences, targets = _build_sequences(scaled, lookback)
    if sequences.size == 0:
        raise ValueError("Not enough data to build LSTM sequences.")

    split_idx = int(len(sequences) * (1 - val_split))
    if split_idx <= 0 or split_idx >= len(sequences):
        raise ValueError("val_split produced empty train or val set")

    x_train = torch.tensor(sequences[:split_idx])
    y_train = torch.tensor(targets[:split_idx])
    x_val = torch.tensor(sequences[split_idx:])
    y_val = torch.tensor(targets[split_idx:])

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = LSTMPredictorModel(len(features_list), hidden_size=hidden_size, num_layers=num_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val), batch_size=batch_size, shuffle=False, drop_last=False
    )

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience = 3
    patience_left = patience

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb)
                val_losses.append(loss_fn(pred, yb).item())
        val_loss = float(np.mean(val_losses)) if val_losses else float("inf")

        if val_loss + 1e-6 < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    train_scores: list[float] = []
    with torch.no_grad():
        for xb, yb in train_loader:
            pred = model(xb)
            error = torch.abs(pred - yb).cpu().numpy()
            for row in error:
                train_scores.append(_score_from_error(row, score_agg))
    threshold_p99 = float(np.percentile(train_scores, 99)) if train_scores else 0.0

    metadata = LSTMMetadata(
        lookback=lookback,
        features=features_list,
        mean=mean.tolist(),
        std=std.tolist(),
        hidden_size=hidden_size,
        num_layers=num_layers,
        score_agg=score_agg,
        threshold_p99=threshold_p99,
    )

    summary = {
        "val_loss": best_val,
        "train_score_p99": threshold_p99,
    }

    return model, metadata, summary


def save_lstm(model: LSTMPredictorModel, metadata: LSTMMetadata, path: Path) -> None:
    torch.save(model.state_dict(), path)
    meta_path = _metadata_path(path)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata.__dict__, f, indent=2)


def load_lstm(path: Path) -> tuple[LSTMPredictorModel, LSTMMetadata]:
    meta_path = _metadata_path(path)
    with meta_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    metadata = LSTMMetadata(**data)
    model = LSTMPredictorModel(
        n_features=len(metadata.features),
        hidden_size=metadata.hidden_size,
        num_layers=metadata.num_layers,
    )
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, metadata


class LSTMPredictorDetector:
    def __init__(self, model: LSTMPredictorModel, metadata: LSTMMetadata) -> None:
        self.model = model
        self.metadata = metadata
        self.features = metadata.features
        self.lookback = metadata.lookback
        self.mean = np.asarray(metadata.mean, dtype=float)
        self.std = np.asarray(metadata.std, dtype=float)
        self._buffer: list[np.ndarray] = []
        self.last_channel_scores = {feature: 0.0 for feature in self.features}

    def update(self, row: dict[str, float] | pd.Series) -> float:
        values = np.array([row.get(feature, np.nan) for feature in self.features], dtype=float)
        scaled = _scale(values, self.mean, self.std)

        if len(self._buffer) < self.lookback:
            self._buffer.append(scaled)
            return float("-inf")

        window = np.stack(self._buffer, axis=0)
        with torch.no_grad():
            inp = torch.tensor(window, dtype=torch.float32).unsqueeze(0)
            pred = self.model(inp).cpu().numpy()[0]

        actual = scaled
        mask = ~np.isnan(values)
        error = np.abs(pred - actual)
        error = np.where(mask, error, 0.0)

        self.last_channel_scores = {
            feature: float(err) for feature, err in zip(self.features, error, strict=False)
        }
        score = _score_from_error(error[mask] if mask.any() else error, self.metadata.score_agg)

        self._buffer.pop(0)
        self._buffer.append(scaled)

        return float(score)
