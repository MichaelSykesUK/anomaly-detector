from pathlib import Path

import json

from anomaly_detector.data.synth import generate_telemetry
from anomaly_detector.detectors.lstm_predictor import save_lstm, train_lstm
from anomaly_detector.cli import run_stream


def test_lstm_smoke(tmp_path: Path) -> None:
    df, _ = generate_telemetry(seconds=80, seed=5)
    model, metadata, _ = train_lstm(
        df,
        lookback=8,
        features=["vibration", "rpm", "actuation", "temp", "current"],
        hidden_size=8,
        num_layers=1,
        epochs=1,
        batch_size=16,
        lr=1e-3,
        val_split=0.2,
        seed=5,
    )

    model_path = tmp_path / "lstm_model.pt"
    save_lstm(model, metadata, model_path)
    assert model_path.exists()
    assert Path(f"{model_path}.json").exists()

    data_path = tmp_path / "data.csv"
    df.to_csv(data_path, index=False)

    out_path = tmp_path / "pred.json"
    run_stream(
        data=data_path,
        truth=None,
        detector="lstm",
        out=out_path,
        model_path=model_path,
        lstm_threshold=0.0,
        lstm_trigger_threshold=None,
        lstm_clear_threshold=None,
        lstm_lookback=None,
        iou_threshold=0.1,
        debug_matches=False,
        context_window_seconds=5.0,
    )

    assert out_path.exists()
    with out_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    assert isinstance(payload, list)
