"""Sequence-level driver with caching.

Detections, camera motion and embeddings are computed once per sequence and
saved, so tracker settings can be compared in seconds without a GPU.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from vdtrack.boxes import xywh_to_xyxy
from vdtrack.data.visdrone import Sequence
from vdtrack.tracking.gmc import CameraMotionEstimator
from vdtrack.tracking.postprocess import filter_short_tracks, interpolate_gaps
from vdtrack.tracking.tracker import Tracker, TrackerConfig


def cache_detections(sequence: Sequence, detector, directory: Path, force: bool = False) -> None:
    """Save ``frame, x1, y1, x2, y2, score, class`` rows for every frame."""
    path = directory / f"{sequence.name}.npz"
    if path.is_file() and not force:
        return
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, frame_path in enumerate(sequence.frame_paths, start=1):
        detections = detector(Image.open(frame_path).convert("RGB"))
        rows.append(np.column_stack([np.full(len(detections), number), detections]))
    np.savez_compressed(path, detections=np.concatenate(rows).reshape(-1, 7))


def load_detections(sequence: Sequence, directory: Path) -> np.ndarray:
    path = directory / f"{sequence.name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the 'detect' command first")
    return np.load(path)["detections"]


def oracle_detections(sequence: Sequence) -> np.ndarray:
    """Ground-truth boxes posing as perfect detections (isolates association errors)."""
    gt = sequence.ground_truth()
    gt = gt[(gt[:, 6] != 0) & (gt[:, 4] > 0) & (gt[:, 5] > 0)]
    boxes = xywh_to_xyxy(gt[:, 2:6])
    return np.column_stack([gt[:, 0], boxes, np.ones(len(gt)), gt[:, 7]])


def camera_motion(sequence: Sequence, detections: np.ndarray, directory: Path) -> np.ndarray:
    """Return ``(num_frames, 2, 3)`` transforms, computing and caching them if needed.

    The cache directory is specific to the detection source because detections
    are used to mask moving objects.
    """
    path = directory / f"{sequence.name}.gmc.npy"
    if path.is_file():
        return np.load(path)
    estimator = CameraMotionEstimator()
    transforms = []
    for number, frame_path in enumerate(sequence.frame_paths, start=1):
        image = cv2.imread(str(frame_path))
        if image is None:
            raise IOError(f"Could not read {frame_path}")
        boxes = detections[(detections[:, 0] == number) & (detections[:, 5] >= 0.3), 1:5]
        transforms.append(estimator(image, boxes))
    result = np.stack(transforms)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(path, result)
    return result


def track_sequence(
    sequence: Sequence,
    detections: np.ndarray,
    config: TrackerConfig,
    cache_dir: Path,
    extractor=None,
) -> tuple[np.ndarray, float]:
    """Track one sequence; returns result rows and seconds spent in association."""
    motion = camera_motion(sequence, detections, cache_dir) if config.camera_motion else None
    features = None
    if config.appearance:
        if extractor is None:
            raise ValueError("This preset uses appearance; pass --reid <checkpoint>")
        features = extractor.cached(sequence, detections, cache_dir)

    tracker = Tracker(config)
    order = np.argsort(detections[:, 0], kind="stable")
    detections = detections[order]
    if features is not None:
        features = features[order]
    bounds = np.searchsorted(detections[:, 0], np.arange(1, len(sequence) + 2))

    outputs, elapsed = [], 0.0
    for number in range(1, len(sequence) + 1):
        lo, hi = bounds[number - 1], bounds[number]
        began = time.perf_counter()
        tracks = tracker.update(
            detections[lo:hi, 1:],
            None if features is None else features[lo:hi],
            None if motion is None else motion[number - 1],
        )
        elapsed += time.perf_counter() - began
        if len(tracks):
            xywh = tracks[:, 1:5].copy()
            xywh[:, 2:] -= xywh[:, :2]
            outputs.append(np.column_stack(
                [np.full(len(tracks), number), tracks[:, 0], xywh, tracks[:, 5], tracks[:, 6]]))
    results = np.concatenate(outputs) if outputs else np.zeros((0, 8))
    results = interpolate_gaps(results, config.interpolate_gap)
    return filter_short_tracks(results, config.min_track_length), elapsed


def write_results(results: np.ndarray, path: Path) -> None:
    """Write the VisDrone MOT submission format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        for frame, track_id, x, y, w, h, score, label in results:
            handle.write(f"{int(frame)},{int(track_id)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},"
                         f"{score:.4f},{int(label)},-1,-1\n")
