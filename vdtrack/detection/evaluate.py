"""COCO-style detection evaluation on VisDrone-DET with pycocotools.

Protocol (following the VisDrone toolkits):
* ground truth and predictions mostly (>= 50 %) inside ignored regions are discarded;
* up to 500 detections per image are scored;
* ``summarize()`` is not used because it hard-codes 100 detections, so the
  numbers are read from pycocotools' precision and recall arrays.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from vdtrack.boxes import covered_fraction, xyxy_to_xywh
from vdtrack.constants import CATEGORY_NAMES, DETECTION_CLASSES, IGNORE_OVERLAP_THRESHOLD
from vdtrack.data.visdrone import DetSample

MAX_DETS = [1, 10, 500]


def outside_ignored(boxes: np.ndarray, ignore_boxes: np.ndarray) -> np.ndarray:
    """Boolean mask of boxes that are not mostly inside ignored regions."""
    return covered_fraction(boxes, ignore_boxes) < IGNORE_OVERLAP_THRESHOLD


def filter_ignored(detections: np.ndarray, ignore_boxes: np.ndarray) -> np.ndarray:
    return detections[outside_ignored(detections[:, :4], ignore_boxes)]


def build_coco(samples: list[DetSample], predictions: dict[str, np.ndarray]) -> tuple[dict, list]:
    """Convert ground truth and ``{image name: (N, 6)}`` predictions to COCO records."""
    images, annotations, results = [], [], []
    for image_id, sample in enumerate(samples, start=1):
        images.append({"id": image_id})
        keep = outside_ignored(sample.boxes, sample.ignore_boxes)
        for box, label in zip(xyxy_to_xywh(sample.boxes[keep]), sample.labels[keep]):
            annotations.append({
                "id": len(annotations) + 1,  # pycocotools treats id 0 as "unmatched"
                "image_id": image_id,
                "category_id": int(label),
                "bbox": box.tolist(),
                "area": float(box[2] * box[3]),
                "iscrowd": 0,
            })
        detections = filter_ignored(predictions[sample.image_path.name], sample.ignore_boxes)
        for box, row in zip(xyxy_to_xywh(detections[:, :4]), detections):
            results.append({
                "image_id": image_id,
                "category_id": int(row[5]),
                "bbox": box.tolist(),
                "score": float(row[4]),
            })
    categories = [{"id": c, "name": CATEGORY_NAMES[c]} for c in DETECTION_CLASSES]
    return {"images": images, "annotations": annotations, "categories": categories}, results


def mean_valid(values: np.ndarray) -> float:
    """Mean over entries pycocotools actually computed (-1 marks 'no ground truth')."""
    values = values[values > -1]
    return float(values.mean()) if values.size else float("nan")


def precision_recall_curve(coco_eval: COCOeval, category_index: int, num_images: int):
    """Score-sorted TP/FP flags for one class at IoU 0.5, all object sizes."""
    # evalImgs is ordered category -> area range -> image; area range 0 is "all".
    num_areas = len(coco_eval.params.areaRng)
    start = category_index * num_areas * num_images
    scores, matched, positives = [], [], 0
    for record in coco_eval.evalImgs[start : start + num_images]:
        if record is None:
            continue
        keep = ~record["dtIgnore"][0].astype(bool)
        scores.extend(np.asarray(record["dtScores"])[keep])
        matched.extend(record["dtMatches"][0][keep] > 0)
        positives += int((np.asarray(record["gtIgnore"]) == 0).sum())
    return np.asarray(scores), np.asarray(matched, dtype=bool), positives


def operating_point(curves: list, threshold: float) -> dict:
    tp = fp = positives = 0
    for scores, matched, count in curves:
        chosen = scores >= threshold
        tp += int(matched[chosen].sum())
        fp += int((~matched[chosen]).sum())
        positives += count
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(threshold), "precision": precision, "recall": recall, "f1": f1}


def evaluate_detections(
    samples: list[DetSample], predictions: dict[str, np.ndarray], fixed_threshold: float = 0.5
) -> dict:
    dataset, results = build_coco(samples, predictions)
    if not results:
        raise ValueError("No detections to evaluate; check the checkpoint and score threshold")
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO()
        ground_truth.dataset = dataset
        ground_truth.createIndex()
        coco_eval = COCOeval(ground_truth, ground_truth.loadRes(results), "bbox")
        coco_eval.params.maxDets = MAX_DETS
        coco_eval.evaluate()
        coco_eval.accumulate()

    precision = coco_eval.eval["precision"]  # [iou, recall, class, area, maxDet]
    recall = coco_eval.eval["recall"]        # [iou, class, area, maxDet]
    metrics = {
        "mAP@0.50": mean_valid(precision[0, :, :, 0, -1]),
        "mAP@0.50:0.95": mean_valid(precision[:, :, :, 0, -1]),
        "mAR@0.50": mean_valid(recall[0, :, 0, -1]),
        "mAR@0.50:0.95": mean_valid(recall[:, :, 0, -1]),
    }
    by_size = {
        name: {
            "mAP@0.50:0.95": mean_valid(precision[:, :, :, i, -1]),
            "mAR@0.50:0.95": mean_valid(recall[:, :, i, -1]),
        }
        for i, name in enumerate(coco_eval.params.areaRngLbl) if name != "all"
    }

    curves = [precision_recall_curve(coco_eval, k, len(samples)) for k in range(len(DETECTION_CLASSES))]
    candidates = [operating_point(curves, t) for t in np.arange(0.05, 0.96, 0.01)]
    best = max(candidates, key=lambda point: point["f1"])
    metrics["Precision"], metrics["Recall"] = best["precision"], best["recall"]

    per_class = {}
    for k, category in enumerate(DETECTION_CLASSES):
        point = operating_point([curves[k]], best["threshold"])
        per_class[CATEGORY_NAMES[category]] = {
            "instances": curves[k][2],
            "Precision": point["precision"],
            "Recall": point["recall"],
            "AP@0.50": mean_valid(precision[0, :, k, 0, -1]),
            "AP@0.50:0.95": mean_valid(precision[:, :, k, 0, -1]),
        }
    return {
        "overall": metrics,
        "best_f1_point": best,
        "fixed_threshold_point": operating_point(curves, fixed_threshold),
        "per_class": per_class,
        "by_size": by_size,
        "num_images": len(samples),
        "max_detections": MAX_DETS[-1],
    }


def format_report(result: dict) -> str:
    lines = ["Detection metrics", "-" * 40]
    best = result["best_f1_point"]
    for key in ("Precision", "Recall", "mAP@0.50", "mAP@0.50:0.95", "mAR@0.50", "mAR@0.50:0.95"):
        lines.append(f"{key:<16}{result['overall'][key]:>8.4f}")
    lines.append(f"(Precision/Recall at IoU 0.5, best-F1 confidence {best['threshold']:.2f})")
    lines.append(f"\n{'class':<18}{'n':>7}{'P':>8}{'R':>8}{'AP50':>8}{'AP':>8}")
    for name, row in result["per_class"].items():
        lines.append(f"{name:<18}{row['instances']:>7}{row['Precision']:>8.3f}{row['Recall']:>8.3f}"
                     f"{row['AP@0.50']:>8.3f}{row['AP@0.50:0.95']:>8.3f}")
    lines.append(f"\n{'size':<10}{'AP':>8}{'AR':>8}")
    for name, row in result["by_size"].items():
        lines.append(f"{name:<10}{row['mAP@0.50:0.95']:>8.3f}{row['mAR@0.50:0.95']:>8.3f}")
    return "\n".join(lines)
