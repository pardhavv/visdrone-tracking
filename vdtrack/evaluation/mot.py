"""HOTA, CLEAR (MOTA, IDSW) and identity metrics using the reference TrackEval code.

Protocol, following the official VisDrone MOT toolkit:
* evaluated classes are pedestrian, car, van, truck and bus;
* boxes mostly inside ignored regions are removed from predictions and ground truth;
* matching happens only within a class.
"""
from __future__ import annotations

import numpy as np

# TrackEval still uses aliases removed in NumPy 1.24; restore them before import.
for _name, _type in (("float", float), ("int", int), ("bool", bool)):
    if _name not in np.__dict__:
        setattr(np, _name, _type)

from trackeval.metrics import CLEAR, HOTA, Identity  # noqa: E402

from vdtrack.boxes import covered_fraction, iou_matrix, xywh_to_xyxy  # noqa: E402
from vdtrack.constants import (  # noqa: E402
    CATEGORY_NAMES, IGNORE_CATEGORIES, IGNORE_OVERLAP_THRESHOLD, MOT_EVAL_CLASSES,
)

HEADLINE = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "Precision", "Recall",
            "FP", "FN", "MT", "ML")


def preprocess(gt: np.ndarray, predictions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return evaluation rows ``frame, id, x, y, w, h, class`` for GT and predictions."""
    ignore = gt[np.isin(gt[:, 7], IGNORE_CATEGORIES)]
    gt_keep = gt[(gt[:, 6] != 0) & np.isin(gt[:, 7], MOT_EVAL_CLASSES) & (gt[:, 4] > 0) & (gt[:, 5] > 0)]
    gt_rows = gt_keep[:, [0, 1, 2, 3, 4, 5, 7]]
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1, 8)
    pred_rows = predictions[np.isin(predictions[:, 7], MOT_EVAL_CLASSES)][:, [0, 1, 2, 3, 4, 5, 7]]

    def outside_ignored(rows: np.ndarray) -> np.ndarray:
        keep = np.ones(len(rows), dtype=bool)
        for frame in np.unique(ignore[:, 0]):
            index = np.flatnonzero(rows[:, 0] == frame)
            covered = covered_fraction(xywh_to_xyxy(rows[index, 2:6]),
                                       xywh_to_xyxy(ignore[ignore[:, 0] == frame, 2:6]))
            keep[index] = covered < IGNORE_OVERLAP_THRESHOLD
        return rows[keep]

    return outside_ignored(gt_rows), outside_ignored(pred_rows)


def to_trackeval(gt: np.ndarray, predictions: np.ndarray, num_frames: int) -> dict:
    """Build the per-sequence, per-class dictionary TrackEval metrics consume."""
    for name, rows in (("ground truth", gt), ("predictions", predictions)):
        if len(rows) and len(np.unique(rows[:, :2], axis=0)) != len(rows):
            raise ValueError(f"Duplicate (frame, id) pairs in {name}")
        if len(rows) and (rows[:, 0].min() < 1 or rows[:, 0].max() > num_frames):
            raise ValueError(f"Frame numbers in {name} fall outside 1..{num_frames}")
    gt_ids = np.unique(gt[:, 1], return_inverse=True)[1].reshape(-1)
    pred_ids = np.unique(predictions[:, 1], return_inverse=True)[1].reshape(-1)
    data = {
        "num_timesteps": num_frames,
        "num_gt_dets": len(gt),
        "num_tracker_dets": len(predictions),
        "num_gt_ids": int(gt_ids.max() + 1) if len(gt) else 0,
        "num_tracker_ids": int(pred_ids.max() + 1) if len(predictions) else 0,
        "gt_ids": [], "tracker_ids": [], "similarity_scores": [],
    }
    for frame in range(1, num_frames + 1):
        g, p = gt[:, 0] == frame, predictions[:, 0] == frame
        data["gt_ids"].append(gt_ids[g].astype(int))
        data["tracker_ids"].append(pred_ids[p].astype(int))
        data["similarity_scores"].append(
            iou_matrix(xywh_to_xyxy(gt[g, 2:6]), xywh_to_xyxy(predictions[p, 2:6])))
    return data


def _summary(hota: dict, clear: dict, identity: dict) -> dict:
    return {
        "HOTA": float(np.mean(hota["HOTA"])),
        "DetA": float(np.mean(hota["DetA"])),
        "AssA": float(np.mean(hota["AssA"])),
        "MOTA": float(clear["MOTA"]),
        "IDF1": float(identity["IDF1"]),
        "IDSW": int(clear["IDSW"]),
        "Precision": float(clear["CLR_Pr"]),
        "Recall": float(clear["CLR_Re"]),
        "FP": int(clear["CLR_FP"]),
        "FN": int(clear["CLR_FN"]),
        "MT": int(clear["MT"]),
        "ML": int(clear["ML"]),
    }


def evaluate_tracking(sequences: list, predictions: dict[str, np.ndarray]) -> dict:
    """``sequences`` are :class:`Sequence` objects; ``predictions`` maps name to result rows."""
    metrics = [HOTA(), CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
               Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False})]
    # results[metric][class][sequence]
    results = [{c: {} for c in MOT_EVAL_CLASSES} for _ in metrics]
    present = set()
    for sequence in sequences:
        gt, pred = preprocess(sequence.ground_truth(), predictions[sequence.name])
        for category in MOT_EVAL_CLASSES:
            data = to_trackeval(gt[gt[:, 6] == category], pred[pred[:, 6] == category], len(sequence))
            if data["num_gt_dets"]:
                present.add(category)
            for m, metric in enumerate(metrics):
                results[m][category][sequence.name] = metric.eval_sequence(data)
    if not present:
        raise ValueError("Ground truth has no boxes of the evaluated classes")

    combined = [{c: metric.combine_sequences(results[m][c]) for c in MOT_EVAL_CLASSES}
                for m, metric in enumerate(metrics)]
    per_class = {CATEGORY_NAMES[c]: _summary(*(combined[m][c] for m in range(3)))
                 for c in MOT_EVAL_CLASSES if c in present}
    # Pooled: every detection counts equally (false positives of all classes included).
    pooled = _summary(*(metric.combine_classes_det_averaged(combined[m])
                        for m, metric in enumerate(metrics)))
    class_average = {key: float(np.mean([row[key] for row in per_class.values()])) for key in HEADLINE}
    for key in ("IDSW", "FP", "FN", "MT", "ML"):
        class_average[key] = pooled[key]  # counts are totals, not averages

    per_sequence = {}
    for sequence in sequences:
        per_sequence[sequence.name] = _summary(*(
            metric.combine_classes_det_averaged({c: results[m][c][sequence.name] for c in MOT_EVAL_CLASSES})
            for m, metric in enumerate(metrics)))
    return {"pooled": pooled, "class_average": class_average,
            "per_class": per_class, "per_sequence": per_sequence}


def format_report(result: dict) -> str:
    def row(name: str, values: dict) -> str:
        return (f"{name:<28}" + "".join(f"{100 * values[k]:>8.2f}" for k in HEADLINE[:5])
                + f"{values['IDSW']:>8}{100 * values['Precision']:>8.2f}{100 * values['Recall']:>8.2f}")

    header = f"{'':<28}" + "".join(f"{h:>8}" for h in (*HEADLINE[:5], "IDSW", "Prec", "Rec"))
    lines = ["Tracking metrics (percent, except IDSW)", header, "-" * len(header),
             row("OVERALL (pooled)", result["pooled"]),
             row("OVERALL (class average)", result["class_average"]), ""]
    lines += [row(name, values) for name, values in result["per_class"].items()] + [""]
    lines += [row(name, values) for name, values in result["per_sequence"].items()]
    return "\n".join(lines)
