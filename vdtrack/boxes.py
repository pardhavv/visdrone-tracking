"""NumPy box geometry. Boxes are ``[x1, y1, x2, y2]`` unless stated otherwise."""
from __future__ import annotations

import numpy as np


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    out[:, 2:] += out[:, :2]
    return out


def xyxy_to_xywh(boxes: np.ndarray) -> np.ndarray:
    out = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    out[:, 2:] -= out[:, :2]
    return out


def area(boxes: np.ndarray) -> np.ndarray:
    return np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)


def intersection_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    size = np.clip(bottom_right - top_left, 0, None)
    return size[..., 0] * size[..., 1]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    inter = intersection_matrix(a, b)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def buffer_boxes(boxes: np.ndarray, ratio: float) -> np.ndarray:
    """Grow each box by ``ratio`` of its size on every side (buffered IoU)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if ratio <= 0:
        return boxes
    pad = (boxes[:, 2:] - boxes[:, :2]) * ratio
    return np.concatenate([boxes[:, :2] - pad, boxes[:, 2:] + pad], axis=1)


def covered_fraction(boxes: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Fraction of each box covered by the *union* of ``regions``.

    The union is computed exactly by coordinate compression, so overlapping
    ignored regions are not counted twice.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    regions = np.asarray(regions, dtype=np.float64).reshape(-1, 4)
    result = np.zeros(len(boxes))
    if not len(boxes) or not len(regions):
        return result
    touching = intersection_matrix(boxes, regions) > 0
    for i, box in enumerate(boxes):
        hits = regions[touching[i]]
        if not len(hits):
            continue
        clipped = np.concatenate(
            [np.maximum(hits[:, :2], box[:2]), np.minimum(hits[:, 2:], box[2:])], axis=1
        )
        xs = np.unique(clipped[:, [0, 2]])
        ys = np.unique(clipped[:, [1, 3]])
        cx = (xs[:-1] + xs[1:]) / 2
        cy = (ys[:-1] + ys[1:]) / 2
        in_x = (cx[:, None] >= clipped[:, 0]) & (cx[:, None] <= clipped[:, 2])
        in_y = (cy[:, None] >= clipped[:, 1]) & (cy[:, None] <= clipped[:, 3])
        covered = (in_x.astype(int) @ in_y.astype(int).T) > 0
        total = (covered * np.outer(np.diff(xs), np.diff(ys))).sum()
        result[i] = total / max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    return result
