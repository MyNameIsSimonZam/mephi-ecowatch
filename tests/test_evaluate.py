import pytest
from scripts.evaluate import evaluate
from ecowatch.demo import demo_document


def test_confusion_matrix():
    cases = [("tp.jpg", True), ("fp.jpg", True), ("tn.jpg", False), ("fn.jpg", False)]
    predictions = {
        "predictions": [
            {
                "filepath": name,
                "detections": [{"category": "1", "conf": 0.9}] if positive else [],
            }
            for name, positive in cases
        ],
    }
    truth = {
        "tp.jpg": True,
        "fp.jpg": False,
        "tn.jpg": False,
        "fn.jpg": True,
        "missing.jpg": True,
    }
    metrics = evaluate(predictions, truth)
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == 0.5
    assert metrics["skipped"] == 1


def test_demo_is_not_validation():
    with pytest.raises(ValueError):
        evaluate(demo_document(), {})


def test_string_labels_do_not_silently_count_as_positive():
    with pytest.raises(ValueError, match="логические значения"):
        evaluate({"predictions": []}, {"empty.jpg": "0"})


def test_failed_frames_are_reported_separately():
    document = {
        "info": None,
        "predictions": [{"filepath": "failed.jpg", "failures": ["DETECTOR"]}],
    }
    metrics = evaluate(document, {"failed.jpg": True})
    assert metrics["evaluated"] == 0
    assert metrics["skipped"] == 1
    assert metrics["accuracy"] is None
