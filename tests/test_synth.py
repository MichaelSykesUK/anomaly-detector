from anomaly_detector.data.synth import generate_telemetry


def test_generate_telemetry_structure() -> None:
    df, truth_intervals = generate_telemetry(seconds=60, seed=123)
    expected_columns = {
        "timestamp",
        "phase",
        "vibration",
        "rpm",
        "actuation",
        "temp",
        "current",
    }
    assert expected_columns.issubset(df.columns)
    assert len(truth_intervals) >= 1
    for interval in truth_intervals:
        assert "start" in interval
        assert "end" in interval
        assert "label" in interval
