"""Render tracking output to a video."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vdtrack.constants import CATEGORY_NAMES


def colour(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id)
    return tuple(int(v) for v in rng.integers(60, 256, size=3))


def render(sequence, results: np.ndarray, output: str | Path, fps: float = 20.0,
           max_width: int = 1280) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for number, path in enumerate(sequence.frame_paths, start=1):
        image = cv2.imread(str(path))
        for _, track_id, x, y, w, h, _, label in results[results[:, 0] == number]:
            track_id = int(track_id)
            shade = colour(track_id)
            cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), shade, 2)
            cv2.putText(image, f"{CATEGORY_NAMES[int(label)]} {track_id}", (int(x), int(y) - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, shade, 1, cv2.LINE_AA)
        scale = min(max_width / image.shape[1], 1.0)
        size = (int(image.shape[1] * scale) // 2 * 2, int(image.shape[0] * scale) // 2 * 2)
        if writer is None:
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not writer.isOpened():
                raise IOError(f"Could not open a video writer for {output}")
        writer.write(cv2.resize(image, size))
    if writer is not None:
        writer.release()
    return output
