from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table
from typer.models import OptionInfo

from anomaly_detector.data.synth import generate_telemetry
from anomaly_detector.detectors.isolation_forest import (
    IsolationForestDetector,
    load_bundle,
    save_bundle,
    train_isolation_forest,
)
from anomaly_detector.detectors.lstm_predictor import (
    LSTMPredictorDetector,
    load_lstm,
    save_lstm,
    train_lstm,
)
from anomaly_detector.detectors.rolling_zscore import RollingZScoreDetector
from anomaly_detector.evaluation.event_metrics import best_iou_matches, event_metrics
from anomaly_detector.streaming.replay import replay_stream

app = typer.Typer(add_completion=False)
console = Console()


DEFAULT_TRIGGER_THRESHOLD = 3.5
DEFAULT_CLEAR_THRESHOLD = 2.5
DEFAULT_CLEAR_PATIENCE = 3
DEFAULT_MIN_EVENT_SAMPLES = 3
DEFAULT_MERGE_GAP_SAMPLES = 2


def _to_iso(value: object) -> str | None:
    if value is None:
        return None
    return pd.to_datetime(value).isoformat()


def _serialize_alerts(alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for alert in alerts:
        serialized.append(
            {
                **alert,
                "timestamp": _to_iso(alert.get("timestamp")),
                "start": _to_iso(alert.get("start")),
                "end": _to_iso(alert.get("end")),
                "context_start": _to_iso(alert.get("context_start")),
                "context_end": _to_iso(alert.get("context_end")),
            }
        )
    return serialized


def _serialize_intervals(intervals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for interval in intervals:
        serialized.append(
            {
                **interval,
                "start": _to_iso(interval.get("start")),
                "end": _to_iso(interval.get("end")),
            }
        )
    return serialized


def _read_truth(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_features(features: str) -> list[str]:
    parsed = [item.strip() for item in features.split(",") if item.strip()]
    if not parsed:
        raise typer.BadParameter("features must be a comma-separated list")
    return parsed


def _coerce_option(value: Any, fallback: Any) -> Any:
    if isinstance(value, OptionInfo):
        return fallback
    return value


@app.command("generate-data")
def generate_data(
    out: Path = typer.Option(Path("data.csv"), help="Output CSV path."),
    truth: Path = typer.Option(Path("truth.json"), help="Output truth intervals JSON."),
    seconds: int = typer.Option(600, help="Duration of the synthetic sequence."),
    seed: int = typer.Option(42, help="Random seed."),
    freq_hz: float = typer.Option(1.0, help="Sampling rate in Hz."),
    time_jitter_seconds: float = typer.Option(0.0, help="Timestamp jitter in seconds."),
) -> None:
    df, truth_intervals = generate_telemetry(
        seconds=seconds, freq_hz=freq_hz, seed=seed, time_jitter_seconds=time_jitter_seconds
    )
    df.to_csv(out, index=False)
    with truth.open("w", encoding="utf-8") as f:
        json.dump(_serialize_intervals(truth_intervals), f, indent=2)

    console.print(f"Wrote data to [bold]{out}[/bold] ({len(df)} rows).")
    console.print(f"Wrote truth intervals to [bold]{truth}[/bold] ({len(truth_intervals)} events).")

    phase_counts = df["phase"].value_counts().to_dict()
    table = Table(title="Phase Summary")
    table.add_column("Phase")
    table.add_column("Rows", justify="right")
    for phase, count in phase_counts.items():
        table.add_row(str(phase), str(count))
    console.print(table)


@app.command("run-stream")
def run_stream(
    data: Path = typer.Option(..., help="Input CSV path."),
    truth: Path | None = typer.Option(None, help="Optional truth intervals JSON."),
    detector: str = typer.Option(
        "rolling_zscore",
        help="Detector to run (rolling_zscore, isolation_forest, lstm).",
    ),
    out: Path = typer.Option(Path("pred.json"), help="Output predictions JSON."),
    window: int = typer.Option(60, help="Rolling z-score window size."),
    min_periods: int = typer.Option(15, help="Rolling z-score minimum points before scoring."),
    trigger_threshold: float = typer.Option(
        DEFAULT_TRIGGER_THRESHOLD, help="Rolling z-score trigger threshold."
    ),
    clear_threshold: float = typer.Option(
        DEFAULT_CLEAR_THRESHOLD, help="Rolling z-score clear threshold."
    ),
    clear_patience: int = typer.Option(
        DEFAULT_CLEAR_PATIENCE,
        help="Rolling z-score samples below clear threshold before ending event.",
    ),
    min_event_samples: int = typer.Option(
        DEFAULT_MIN_EVENT_SAMPLES, help="Rolling z-score minimum samples per event."
    ),
    merge_gap_samples: int = typer.Option(
        DEFAULT_MERGE_GAP_SAMPLES, help="Rolling z-score gap in samples to merge events."
    ),
    phase_aware: bool = typer.Option(False, help="Use phase-aware rolling stats."),
    model_path: Path | None = typer.Option(None, help="Isolation Forest model path."),
    window_size: int = typer.Option(20, help="Isolation Forest window size."),
    if_threshold: float = typer.Option(0.0, help="Isolation Forest anomaly score threshold."),
    if_warmup_windows: int = typer.Option(1, help="Isolation Forest warmup windows to skip."),
    if_ewma_alpha: float = typer.Option(0.3, help="Isolation Forest EWMA smoothing alpha."),
    lstm_threshold: float | None = typer.Option(
        None, help="LSTM anomaly threshold (overrides trigger/clear)."
    ),
    lstm_trigger_threshold: float | None = typer.Option(
        None, help="LSTM trigger threshold (defaults to model p99)."
    ),
    lstm_clear_threshold: float | None = typer.Option(
        None, help="LSTM clear threshold (defaults to 0.8 * trigger)."
    ),
    lstm_lookback: int | None = typer.Option(
        None, help="Override LSTM lookback (model default)."
    ),
    context_window_seconds: float = typer.Option(10.0, help="Context window in seconds."),
    iou_threshold: float = typer.Option(0.1, help="IoU threshold for matching."),
    debug_matches: bool = typer.Option(False, help="Print best IoU match per truth event."),
) -> None:
    df = pd.read_csv(data)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    detector_choice = _coerce_option(detector, "rolling_zscore")
    detector_choice = str(detector_choice).lower().strip()
    window = int(_coerce_option(window, 60))
    min_periods = int(_coerce_option(min_periods, 15))
    clear_patience = int(_coerce_option(clear_patience, DEFAULT_CLEAR_PATIENCE))
    min_event_samples = int(_coerce_option(min_event_samples, DEFAULT_MIN_EVENT_SAMPLES))
    merge_gap_samples = int(_coerce_option(merge_gap_samples, DEFAULT_MERGE_GAP_SAMPLES))
    context_window_seconds = float(_coerce_option(context_window_seconds, 10.0))

    if detector_choice == "rolling_zscore":
        detector_impl = RollingZScoreDetector(
            window=window,
            min_periods=min_periods,
            phase_aware=phase_aware,
        )
        alerts = replay_stream(
            df,
            detector_impl,
            trigger_threshold=trigger_threshold,
            clear_threshold=clear_threshold,
            clear_patience=clear_patience,
            min_event_samples=min_event_samples,
            merge_gap_samples=merge_gap_samples,
            context_window_seconds=context_window_seconds,
            detector_name="rolling_zscore",
        )
    elif detector_choice == "isolation_forest":
        if model_path is None:
            raise typer.BadParameter("--model-path is required for isolation_forest.")
        bundle = load_bundle(model_path)
        if window_size != bundle.window_size:
            console.print(
                f"[yellow]Using window_size={bundle.window_size} from model bundle.[/yellow]"
            )
        detector_impl = IsolationForestDetector(
            bundle,
            warmup_windows=if_warmup_windows,
            ewma_alpha=if_ewma_alpha,
        )
        alerts = replay_stream(
            df,
            detector_impl,
            trigger_threshold=if_threshold,
            clear_threshold=if_threshold,
            clear_patience=clear_patience,
            min_event_samples=min_event_samples,
            merge_gap_samples=merge_gap_samples,
            context_window_seconds=context_window_seconds,
            detector_name="isolation_forest",
        )
    elif detector_choice == "lstm":
        if model_path is None:
            raise typer.BadParameter("--model-path is required for lstm.")
        model, metadata = load_lstm(model_path)
        if lstm_lookback is not None and lstm_lookback != metadata.lookback:
            console.print(
                f"[yellow]Using lookback={metadata.lookback} from model metadata.[/yellow]"
            )
        detector_impl = LSTMPredictorDetector(model, metadata)
        if lstm_threshold is not None:
            trigger = lstm_threshold
            clear = lstm_threshold
        else:
            trigger = lstm_trigger_threshold or metadata.threshold_p99
            clear = lstm_clear_threshold or (trigger * 0.8)
        alerts = replay_stream(
            df,
            detector_impl,
            trigger_threshold=trigger,
            clear_threshold=clear,
            clear_patience=clear_patience,
            min_event_samples=min_event_samples,
            merge_gap_samples=merge_gap_samples,
            context_window_seconds=context_window_seconds,
            detector_name="lstm",
        )
    else:
        raise typer.BadParameter("Detector must be rolling_zscore, isolation_forest, or lstm.")

    with out.open("w", encoding="utf-8") as f:
        json.dump(_serialize_alerts(alerts), f, indent=2)

    console.print(f"Generated [bold]{len(alerts)}[/bold] alerts -> [bold]{out}[/bold].")

    if truth is not None:
        truth_intervals = _read_truth(truth)
        metrics = event_metrics(truth_intervals, alerts, iou_threshold=iou_threshold)
        _print_metrics(metrics)
        if debug_matches:
            _print_debug_matches(best_iou_matches(truth_intervals, alerts))


@app.command("train-if")
def train_if(
    data: Path = typer.Option(..., help="Training CSV path."),
    model: Path = typer.Option(..., help="Output model path (.joblib or .pkl)."),
    window_size: int = typer.Option(20, help="Window size for feature generation."),
    contamination: float = typer.Option(0.01, help="Expected anomaly fraction."),
    seed: int = typer.Option(42, help="Random seed."),
    truth: Path | None = typer.Option(None, help="Optional truth intervals JSON."),
    compare: bool = typer.Option(False, help="Compare rolling z-score vs isolation forest."),
    if_threshold: float = typer.Option(0.0, help="Isolation Forest anomaly score threshold."),
    if_warmup_windows: int = typer.Option(1, help="Isolation Forest warmup windows to skip."),
    if_ewma_alpha: float = typer.Option(0.3, help="Isolation Forest EWMA smoothing alpha."),
) -> None:
    df = pd.read_csv(data)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    bundle = train_isolation_forest(
        df,
        window_size=window_size,
        contamination=contamination,
        random_state=seed,
    )
    save_bundle(bundle, model)
    console.print(f"Trained Isolation Forest -> [bold]{model}[/bold].")

    if compare:
        if truth is None:
            raise typer.BadParameter("--truth is required with --compare.")
        truth_intervals = _read_truth(truth)

        z_detector = RollingZScoreDetector()
        z_alerts = replay_stream(
            df,
            z_detector,
            trigger_threshold=DEFAULT_TRIGGER_THRESHOLD,
            clear_threshold=DEFAULT_CLEAR_THRESHOLD,
            clear_patience=DEFAULT_CLEAR_PATIENCE,
            min_event_samples=DEFAULT_MIN_EVENT_SAMPLES,
            merge_gap_samples=DEFAULT_MERGE_GAP_SAMPLES,
            context_window_seconds=10.0,
            detector_name="rolling_zscore",
        )
        z_metrics = event_metrics(truth_intervals, z_alerts)

        if_detector = IsolationForestDetector(
            bundle,
            warmup_windows=if_warmup_windows,
            ewma_alpha=if_ewma_alpha,
        )
        if_alerts = replay_stream(
            df,
            if_detector,
            trigger_threshold=if_threshold,
            clear_threshold=if_threshold,
            clear_patience=DEFAULT_CLEAR_PATIENCE,
            min_event_samples=DEFAULT_MIN_EVENT_SAMPLES,
            merge_gap_samples=DEFAULT_MERGE_GAP_SAMPLES,
            context_window_seconds=10.0,
            detector_name="isolation_forest",
        )
        if_metrics = event_metrics(truth_intervals, if_alerts)

        _print_comparison(z_metrics, if_metrics)


@app.command("train-lstm")
def train_lstm_command(
    data: Path = typer.Option(..., help="Training CSV path."),
    model_path: Path = typer.Option(..., help="Output model path (.pt)."),
    lookback: int = typer.Option(30, help="Lookback window length."),
    epochs: int = typer.Option(20, help="Training epochs."),
    batch_size: int = typer.Option(64, help="Batch size."),
    lr: float = typer.Option(1e-3, help="Learning rate."),
    features: str = typer.Option(
        "vibration,rpm,actuation,temp,current",
        help="Comma-separated feature list.",
    ),
    val_split: float = typer.Option(0.2, help="Validation split fraction."),
    seed: int = typer.Option(42, help="Random seed."),
    hidden_size: int = typer.Option(32, help="LSTM hidden size."),
    num_layers: int = typer.Option(1, help="Number of LSTM layers."),
    score_agg: str = typer.Option("l2", help="Score aggregation: l2, mean, max."),
) -> None:
    df = pd.read_csv(data)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    feature_list = _parse_features(features)

    model, metadata, summary = train_lstm(
        df,
        lookback=lookback,
        features=feature_list,
        hidden_size=hidden_size,
        num_layers=num_layers,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        val_split=val_split,
        seed=seed,
        score_agg=score_agg,
    )
    save_lstm(model, metadata, model_path)

    console.print(f"Trained LSTM -> [bold]{model_path}[/bold].")
    console.print(
        f"Val loss: {summary['val_loss']:.6f} | Suggested threshold (p99): {summary['train_score_p99']:.4f}"
    )


@app.command("evaluate")
def evaluate(
    truth: Path = typer.Option(..., help="Truth intervals JSON."),
    pred: Path = typer.Option(..., help="Predicted intervals JSON."),
    iou_threshold: float = typer.Option(0.1, help="IoU threshold for matching."),
    debug_matches: bool = typer.Option(False, help="Print best IoU match per truth event."),
) -> None:
    truth_intervals = _read_truth(truth)
    with pred.open("r", encoding="utf-8") as f:
        predicted_intervals = json.load(f)

    metrics = event_metrics(truth_intervals, predicted_intervals, iou_threshold=iou_threshold)
    _print_metrics(metrics)
    if debug_matches:
        _print_debug_matches(best_iou_matches(truth_intervals, predicted_intervals))


def _print_metrics(metrics: dict[str, float | int]) -> None:
    table = Table(title="Event Metrics")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("precision", f"{metrics['precision']:.3f}")
    table.add_row("recall", f"{metrics['recall']:.3f}")
    table.add_row("f1", f"{metrics['f1']:.3f}")
    table.add_row("tp", str(metrics["tp"]))
    table.add_row("fp", str(metrics["fp"]))
    table.add_row("fn", str(metrics["fn"]))
    table.add_row("alerts_per_minute", f"{metrics['alerts_per_minute']:.3f}")
    console.print(table)


def _print_comparison(z_metrics: dict[str, float | int], if_metrics: dict[str, float | int]) -> None:
    table = Table(title="Detector Comparison")
    table.add_column("Detector")
    table.add_column("precision", justify="right")
    table.add_column("recall", justify="right")
    table.add_column("f1", justify="right")
    table.add_column("alerts/min", justify="right")

    table.add_row(
        "rolling_zscore",
        f"{z_metrics['precision']:.3f}",
        f"{z_metrics['recall']:.3f}",
        f"{z_metrics['f1']:.3f}",
        f"{z_metrics['alerts_per_minute']:.3f}",
    )
    table.add_row(
        "isolation_forest",
        f"{if_metrics['precision']:.3f}",
        f"{if_metrics['recall']:.3f}",
        f"{if_metrics['f1']:.3f}",
        f"{if_metrics['alerts_per_minute']:.3f}",
    )
    console.print(table)


def _print_debug_matches(matches: list[dict[str, object]]) -> None:
    table = Table(title="Best IoU Matches")
    table.add_column("truth_start")
    table.add_column("truth_end")
    table.add_column("label")
    table.add_column("pred_start")
    table.add_column("pred_end")
    table.add_column("iou", justify="right")

    def _fmt(value: object) -> str:
        return _to_iso(value) or "-"

    for match in matches:
        table.add_row(
            _fmt(match["truth_start"]),
            _fmt(match["truth_end"]),
            str(match.get("truth_label") or "-"),
            _fmt(match.get("pred_start")),
            _fmt(match.get("pred_end")),
            f"{match['iou']:.3f}",
        )
    console.print(table)


if __name__ == "__main__":
    app()
