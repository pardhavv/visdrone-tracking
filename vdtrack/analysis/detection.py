"""Where do detections fail? Recall by occlusion and size, and class confusions."""
from __future__ import annotations

import numpy as np

from vdtrack.boxes import iou_matrix
from vdtrack.constants import CATEGORY_NAMES, DETECTION_CLASSES
from vdtrack.data.visdrone import DetSample
from vdtrack.detection.evaluate import filter_ignored, outside_ignored

SIZE_BINS = ((0, 16), (16, 32), (32, 96), (96, np.inf))  # sqrt(area) in pixels
OCCLUSION_NAMES = ("none", "partial", "heavy")


def greedy_match(detections: np.ndarray, boxes: np.ndarray, iou_threshold: float = 0.5) -> np.ndarray:
    """Class-agnostic matching in score order; returns the detection index per GT box (-1 = missed)."""
    assigned = np.full(len(boxes), -1)
    if not len(detections) or not len(boxes):
        return assigned
    overlap = iou_matrix(detections[:, :4], boxes)
    for i in np.argsort(-detections[:, 4], kind="stable"):
        candidates = np.where(assigned == -1, overlap[i], -1.0)
        best = int(candidates.argmax())
        if candidates[best] >= iou_threshold:
            assigned[best] = i
    return assigned


def analyse(samples: list[DetSample], predictions: dict[str, np.ndarray], threshold: float) -> dict:
    """"Localised" means some box overlaps the object; "correct" also needs the right class."""
    size = {f"{lo}-{hi if np.isfinite(hi) else 'inf'}px": np.zeros(3, int) for lo, hi in SIZE_BINS}
    occlusion = {name: np.zeros(3, int) for name in OCCLUSION_NAMES}
    n = max(DETECTION_CLASSES) + 1
    confusion = np.zeros((n, n), int)  # [true class, predicted class]; column 0 = missed

    for sample in samples:
        detections = predictions[sample.image_path.name]
        detections = filter_ignored(detections[detections[:, 4] >= threshold], sample.ignore_boxes)
        valid = outside_ignored(sample.boxes, sample.ignore_boxes)
        boxes, labels, occluded = sample.boxes[valid], sample.labels[valid], sample.occlusion[valid]
        assigned = greedy_match(detections, boxes)
        sides = np.sqrt(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1))
        for box_index, det_index in enumerate(assigned):
            truth = int(labels[box_index])
            predicted = int(detections[det_index, 5]) if det_index >= 0 else 0
            confusion[truth, predicted] += 1
            counts = np.array([1, det_index >= 0, predicted == truth], dtype=int)
            for (lo, hi), key in zip(SIZE_BINS, size):
                if lo <= sides[box_index] < hi:
                    size[key] += counts
            level = min(int(occluded[box_index]), 2)
            occlusion[OCCLUSION_NAMES[level]] += counts

    def rates(table: dict) -> dict:
        return {key: {"objects": int(v[0]),
                      "localised_recall": float(v[1] / v[0]) if v[0] else None,
                      "correct_recall": float(v[2] / v[0]) if v[0] else None}
                for key, v in table.items()}

    confusions = []
    for truth in DETECTION_CLASSES:
        total = confusion[truth].sum()
        for predicted in DETECTION_CLASSES:
            if predicted != truth and confusion[truth, predicted]:
                confusions.append({"true": CATEGORY_NAMES[truth], "predicted": CATEGORY_NAMES[predicted],
                                   "count": int(confusion[truth, predicted]),
                                   "share_of_true": float(confusion[truth, predicted] / total)})
    confusions.sort(key=lambda row: -row["count"])
    return {"threshold": threshold, "by_size": rates(size), "by_occlusion": rates(occlusion),
            "top_confusions": confusions[:10]}
