from ecowatch.analysis import normalize, summarize, taxon, confidence
from ecowatch.demo import demo_document


def test_demo_metrics():
    report = summarize(normalize(demo_document()))
    assert report["metrics"] == {
        "images": 18,
        "valid": 17,
        "animal_frames": 11,
        "animal_detections": 11,
        "species": 3,
        "human_frames": 2,
        "no_detection": 4,
        "errors": 1,
        "review": 2,
        "alerts": 4,
    }
    assert sum(x["images"] for x in report["trend"]) == 17


def test_threshold_and_uncertain_taxon():
    report = summarize(normalize(demo_document()), 0.95, 0.95)
    assert report["metrics"]["animal_frames"] == 1
    assert report["metrics"]["species"] == 1
    assert report["metrics"]["human_frames"] == 0


def test_metadata_and_multiple_objects():
    doc = {
        "predictions": [
            {
                "filepath": "a/b.jpg",
                "detections": [
                    {
                        "category": "1",
                        "conf": 0.9,
                        "processed_classification": {
                            "class": "x;Mammalia;Carnivora;Canidae;Vulpes;vulpes;fox",
                            "score": 0.8,
                        },
                    },
                    {"category": "1", "conf": 0.9},
                    {"category": "2", "conf": 0.8},
                ],
            }
        ]
    }
    rows = normalize(
        doc, {"b.jpg": {"name": "photo.jpg", "date": "2026-01-02", "camera": "A"}}
    )
    m = summarize(rows)["metrics"]
    assert m["animal_frames"] == 1 and m["animal_detections"] == 2
    assert m["species"] == 1 and m["human_frames"] == 1 and m["review"] == 1
    assert rows[0]["file"] == "photo.jpg" and rows[0]["date"] == "2026-01-02"


def test_legacy_classification_not_duplicated():
    data = {
        "predictions": [
            {
                "filepath": "x.jpg",
                "prediction": "id;Mammalia;Carnivora;Canidae;Vulpes;vulpes;fox",
                "prediction_score": 0.9,
                "detections": [{"category": "1", "conf": 0.9}],
            }
        ]
    }
    assert summarize(normalize(data))["metrics"]["species"] == 1
    data["predictions"][0]["detections"].append({"category": "1", "conf": 0.9})
    assert summarize(normalize(data))["metrics"]["species"] == 0


def test_missing_output_and_bad_confidence():
    m = summarize(
        normalize(
            {
                "predictions": [
                    {"filepath": "a.jpg", "failures": ["DETECTOR"]},
                    {"filepath": "b.jpg", "detections": []},
                ]
            }
        )
    )["metrics"]
    assert m["errors"] == 1 and m["no_detection"] == 1 and m["valid"] == 1
    assert confidence(float("nan")) == 0 and confidence(2) == 0
    assert not taxon("id;Mammalia;Carnivora;Canidae;Vulpes;;fox")["species"]
