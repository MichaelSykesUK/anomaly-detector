from anomaly_detector.data.synth import generate_telemetry
from anomaly_detector.detectors.isolation_forest import IsolationForestDetector, train_isolation_forest
from anomaly_detector.streaming.replay import replay_stream


def test_isolation_forest_smoke() -> None:
    df, _ = generate_telemetry(seconds=90, seed=7)
    bundle = train_isolation_forest(df, window_size=10, contamination=0.05, random_state=7)
    detector = IsolationForestDetector(bundle)

    alerts = replay_stream(
        df,
        detector,
        trigger_threshold=-1.0,
        clear_threshold=-1.0,
        clear_patience=1,
        min_event_samples=1,
        merge_gap_samples=0,
        context_window_seconds=5.0,
        detector_name="isolation_forest",
    )

    assert len(alerts) >= 1
