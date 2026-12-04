"""Global (camera) motion compensation with sparse optical flow."""
from __future__ import annotations

import cv2
import numpy as np

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


class CameraMotionEstimator:
    """Estimate the 2x3 transform mapping the previous frame onto the current one.

    Corners are tracked with pyramidal Lucas-Kanade. Pixels inside detections
    are excluded so moving objects do not bias the estimate, and RANSAC rejects
    the remaining outliers. Falls back to identity when estimation fails.
    """

    def __init__(self, downscale: float = 2.0, max_corners: int = 1000, min_matches: int = 10):
        self.downscale = downscale
        self.max_corners = max_corners
        self.min_matches = min_matches
        self.previous: np.ndarray | None = None
        self.previous_points: np.ndarray | None = None

    def __call__(self, frame_bgr: np.ndarray, boxes: np.ndarray | None = None) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.downscale != 1:
            gray = cv2.resize(gray, None, fx=1 / self.downscale, fy=1 / self.downscale,
                              interpolation=cv2.INTER_AREA)
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        if boxes is not None:
            for box in np.asarray(boxes).reshape(-1, 4) / self.downscale:
                x1, y1 = np.maximum(np.floor(box[:2]), 0).astype(int)
                x2, y2 = np.maximum(np.ceil(box[2:]), 0).astype(int)
                mask[y1:y2, x1:x2] = 0
        points = cv2.goodFeaturesToTrack(gray, self.max_corners, 0.01, 7, mask=mask)

        affine = IDENTITY.copy()
        if self.previous is not None and self.previous_points is not None and self.previous.shape == gray.shape:
            moved, status, _ = cv2.calcOpticalFlowPyrLK(
                self.previous, gray, self.previous_points, None, winSize=(21, 21), maxLevel=3
            )
            good = status.reshape(-1) == 1
            if good.sum() >= self.min_matches:
                estimate, _ = cv2.estimateAffinePartial2D(
                    self.previous_points[good], moved[good], method=cv2.RANSAC, ransacReprojThreshold=3.0
                )
                if estimate is not None:
                    affine = estimate.astype(np.float64)
                    affine[:, 2] *= self.downscale
        self.previous, self.previous_points = gray, points
        return affine
