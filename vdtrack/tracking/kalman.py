"""Constant-velocity Kalman filter over ``[cx, cy, w, h]``.

Noise scales with box size (as in BoT-SORT), so a 12-pixel pedestrian and a
200-pixel bus get proportionate uncertainty.
"""
from __future__ import annotations

import numpy as np

STD_POSITION = 1.0 / 20
STD_VELOCITY = 1.0 / 160

_TRANSITION = np.eye(8)
_TRANSITION[:4, 4:] = np.eye(4)
_OBSERVATION = np.eye(4, 8)


def to_cxcywh(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box[:4]
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=np.float64)


def _scale(mean: np.ndarray) -> np.ndarray:
    w, h = max(mean[2], 1.0), max(mean[3], 1.0)
    return np.array([w, h, w, h])


class KalmanBox:
    def __init__(self, box: np.ndarray):
        measurement = to_cxcywh(box)
        self.mean = np.concatenate([measurement, np.zeros(4)])
        scale = _scale(self.mean)
        std = np.concatenate([2 * STD_POSITION * scale, 10 * STD_VELOCITY * scale])
        self.covariance = np.diag(std**2)

    def predict(self) -> None:
        scale = _scale(self.mean)
        std = np.concatenate([STD_POSITION * scale, STD_VELOCITY * scale])
        self.mean = _TRANSITION @ self.mean
        self.mean[2:4] = np.maximum(self.mean[2:4], 1.0)
        self.covariance = _TRANSITION @ self.covariance @ _TRANSITION.T + np.diag(std**2)

    def update(self, box: np.ndarray) -> None:
        noise = np.diag((STD_POSITION * _scale(self.mean)) ** 2)
        projected = _OBSERVATION @ self.covariance @ _OBSERVATION.T + noise
        gain = np.linalg.solve(projected, _OBSERVATION @ self.covariance).T
        self.mean = self.mean + gain @ (to_cxcywh(box) - _OBSERVATION @ self.mean)
        self.covariance = self.covariance - gain @ projected @ gain.T

    def apply_camera_motion(self, affine: np.ndarray) -> None:
        """Move the state into the current frame using a 2x3 similarity transform."""
        linear, shift = affine[:, :2], affine[:, 2]
        zoom = float(np.sqrt(abs(np.linalg.det(linear))))
        transform = np.zeros((8, 8))
        transform[0:2, 0:2] = linear          # centre
        transform[4:6, 4:6] = linear          # centre velocity
        transform[2:4, 2:4] = np.eye(2) * zoom  # axis-aligned size only rescales
        transform[6:8, 6:8] = np.eye(2) * zoom
        self.mean = transform @ self.mean
        self.mean[:2] += shift
        self.covariance = transform @ self.covariance @ transform.T

    @property
    def box(self) -> np.ndarray:
        cx, cy, w, h = self.mean[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
