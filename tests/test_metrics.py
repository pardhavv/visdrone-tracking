import numpy as np
import pytest

from vdtrack.data.visdrone import load_det_split, load_mot_split
from vdtrack.detection.evaluate import evaluate_detections
from vdtrack.evaluation.mot import evaluate_tracking


def perfect_predictions(sample):
    n = len(sample.boxes)
    return np.column_stack([sample.boxes, np.full(n, 0.9), sample.labels]).reshape(n, 6)


def test_perfect_detections_score_one(det_root):
    samples = load_det_split(det_root)
    predictions = {s.image_path.name: perfect_predictions(s) for s in samples}
    overall = evaluate_detections(samples, predictions)["overall"]
    for value in overall.values():
        assert value == pytest.approx(1.0)


def test_detections_inside_ignored_regions_are_not_false_positives(det_root):
    samples = load_det_split(det_root)
    extra = np.array([[420, 320, 450, 350, 0.99, 4]])
    predictions = {s.image_path.name: np.vstack([perfect_predictions(s), extra]) for s in samples}
    assert evaluate_detections(samples, predictions)["overall"]["Precision"] == pytest.approx(1.0)


def test_false_positive_and_miss_hand_computed(det_root):
    samples = load_det_split(det_root)
    predictions = {}
    for s in samples:  # find the car, miss the pedestrian, add one spurious car
        car = perfect_predictions(s)[:1]
        spurious = np.array([[700, 50, 750, 90, 0.9, 4]])
        predictions[s.image_path.name] = np.vstack([car, spurious])
    overall = evaluate_detections(samples, predictions)["overall"]
    assert overall["Precision"] == pytest.approx(0.5)
    assert overall["Recall"] == pytest.approx(0.5)


def test_ground_truth_inside_ignored_regions_is_not_a_miss(det_root):
    annotation = det_root / "annotations" / "0.txt"
    annotation.write_text(annotation.read_text() + "420,320,20,20,1,4,0,0\n")
    samples = load_det_split(det_root)
    predictions = {s.image_path.name: perfect_predictions(s)[:2] for s in samples}
    assert evaluate_detections(samples, predictions)["overall"]["Recall"] == pytest.approx(1.0)


def to_results(gt):
    return np.column_stack([gt[:, :6], np.ones(len(gt)), gt[:, 7]])


def test_perfect_tracking(mot_root):
    sequence = load_mot_split(mot_root)[0]
    result = evaluate_tracking([sequence], {sequence.name: to_results(sequence.ground_truth())})
    for key in ("HOTA", "MOTA", "IDF1", "Precision", "Recall"):
        assert result["pooled"][key] == pytest.approx(1.0)
    assert result["pooled"]["IDSW"] == 0


def test_one_identity_switch_hand_computed(mot_root):
    sequence = load_mot_split(mot_root)[0]
    results = to_results(sequence.ground_truth())
    results[(results[:, 1] == 1) & (results[:, 0] > 6), 1] = 99
    pooled = evaluate_tracking([sequence], {sequence.name: results})["pooled"]
    assert pooled["IDSW"] == 1
    assert pooled["MOTA"] == pytest.approx(1 - 1 / 36)
    assert pooled["IDF1"] == pytest.approx(30 / 36)  # the shorter half of one track is lost
    # 24 detections associate perfectly; the 12 of the split track score 6/12.
    assert pooled["HOTA"] == pytest.approx(np.sqrt((24 + 12 * 0.5) / 36))


def test_wrong_class_is_not_a_match(mot_root):
    sequence = load_mot_split(mot_root)[0]
    results = to_results(sequence.ground_truth())
    results[results[:, 7] == 4, 7] = 5
    pooled = evaluate_tracking([sequence], {sequence.name: results})["pooled"]
    assert pooled["FP"] == 12 and pooled["FN"] == 12
