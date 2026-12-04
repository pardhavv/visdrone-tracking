"""Assignment between predicted tracks and detections."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from vdtrack.boxes import buffer_boxes, iou_matrix

FORBIDDEN = 1e5


def assign(cost: np.ndarray, max_cost: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Minimum-cost matching where pairs above ``max_cost`` are not allowed."""
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return [], list(range(rows)), list(range(cols))
    gated = np.where(cost <= max_cost, cost, FORBIDDEN)
    r, c = linear_sum_assignment(gated)
    matches = [(int(i), int(j)) for i, j in zip(r, c) if gated[i, j] < FORBIDDEN]
    matched_rows = {i for i, _ in matches}
    matched_cols = {j for _, j in matches}
    return (
        matches,
        [i for i in range(rows) if i not in matched_rows],
        [j for j in range(cols) if j not in matched_cols],
    )


def similarity(track_boxes: np.ndarray, det_boxes: np.ndarray, buffer: float) -> np.ndarray:
    return iou_matrix(buffer_boxes(track_boxes, buffer), buffer_boxes(det_boxes, buffer))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance in [0, 1] between L2-normalised embeddings."""
    return np.clip((1.0 - a @ b.T) / 2.0, 0.0, 1.0)


def fuse_appearance(
    motion_cost: np.ndarray,
    appearance: np.ndarray,
    overlap: np.ndarray,
    appearance_threshold: float,
    proximity_iou: float,
) -> np.ndarray:
    """BoT-SORT style fusion: appearance may only help pairs that are close and similar."""
    gated = np.where((appearance <= appearance_threshold) & (overlap >= proximity_iou), appearance, 1.0)
    return np.minimum(motion_cost, gated)
