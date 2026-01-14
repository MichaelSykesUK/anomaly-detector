import pandas as pd

from anomaly_detector.detectors.rolling_zscore import scores_to_intervals


def test_hysteresis_min_event_samples_filters_spike() -> None:
    timestamps = pd.date_range("2024-01-01", periods=10, freq="s")
    scores = [0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    intervals = scores_to_intervals(
        timestamps,
        scores,
        trigger_threshold=3.5,
        clear_threshold=2.5,
        clear_patience=2,
        min_event_samples=2,
        merge_gap_samples=0,
    )

    assert intervals == []
