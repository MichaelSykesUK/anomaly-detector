import pytest

from anomaly_detector.evaluation.event_metrics import event_metrics


def test_event_metrics_overlap_case() -> None:
    truth = [
        {
            "start": "2024-01-01T00:00:00",
            "end": "2024-01-01T00:00:10",
            "label": "burst",
        }
    ]
    pred = [
        {
            "start": "2024-01-01T00:00:05",
            "end": "2024-01-01T00:00:15",
            "score": 4.2,
        }
    ]
    metrics = event_metrics(truth, pred, iou_threshold=0.2)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
