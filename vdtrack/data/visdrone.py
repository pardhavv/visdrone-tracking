"""Parsers for the VisDrone DET and MOT directory layouts.

DET line: ``x, y, w, h, score, category, truncation, occlusion``
MOT line: ``frame, track_id, x, y, w, h, score, category, truncation, occlusion``

In ground truth, ``score == 0`` means the box is excluded from evaluation.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vdtrack.boxes import xywh_to_xyxy
from vdtrack.constants import DETECTION_CLASSES

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def read_rows(path: Path, num_columns: int) -> np.ndarray:
    """Read a comma-separated annotation file, tolerating trailing commas."""
    rows = []
    for line_number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        fields = [f for f in line.strip().split(",") if f.strip() != ""]
        if not fields:
            continue
        if len(fields) < num_columns:
            raise ValueError(f"{path}:{line_number}: expected {num_columns} fields, got {len(fields)}")
        rows.append([float(f) for f in fields[:num_columns]])
    return np.asarray(rows, dtype=np.float64).reshape(-1, num_columns)


@dataclass
class DetSample:
    image_path: Path
    boxes: np.ndarray        # (N, 4) xyxy, objects of the ten detection classes
    labels: np.ndarray       # (N,) raw category ids
    occlusion: np.ndarray    # (N,) 0 none, 1 partial, 2 heavy
    truncation: np.ndarray   # (N,)
    ignore_boxes: np.ndarray  # (M, 4) regions excluded from training and evaluation


def parse_det_annotation(image_path: Path, annotation_path: Path) -> DetSample:
    rows = read_rows(annotation_path, 8)
    boxes = xywh_to_xyxy(rows[:, :4])
    category = rows[:, 5].astype(np.int64)
    valid_size = (rows[:, 2] > 0) & (rows[:, 3] > 0)
    is_object = np.isin(category, DETECTION_CLASSES) & (rows[:, 4] != 0) & valid_size
    # As in the DET toolkit, only category 0 marks an ignored *region*.
    is_ignore = (category == 0) & valid_size
    return DetSample(
        image_path=image_path,
        boxes=boxes[is_object],
        labels=category[is_object],
        occlusion=rows[is_object, 7].astype(np.int64),
        truncation=rows[is_object, 6].astype(np.int64),
        ignore_boxes=boxes[is_ignore],
    )


def load_det_split(root: str | Path, limit: int | None = None) -> list[DetSample]:
    """Load a DET split directory containing ``images/`` and ``annotations/``."""
    root = Path(root)
    image_dir, annotation_dir = root / "images", root / "annotations"
    if not image_dir.is_dir() or not annotation_dir.is_dir():
        raise FileNotFoundError(f"{root} must contain images/ and annotations/ (see README, 'Data')")
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if limit:
        images = images[:limit]
    samples = []
    for image_path in images:
        annotation_path = annotation_dir / f"{image_path.stem}.txt"
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Missing annotation for {image_path.name}: {annotation_path}")
        samples.append(parse_det_annotation(image_path, annotation_path))
    if not samples:
        raise FileNotFoundError(f"No images found in {image_dir}")
    return samples


def split_train_dev(samples: list[DetSample], dev_fraction: float, seed: int = 0):
    """Hold out part of DET train for checkpoint selection and tuning.

    Images sharing a filename prefix come from the same source footage and look
    alike, so whole groups are assigned to one side. The split is deterministic.
    """
    if dev_fraction <= 0:
        return samples, []
    groups: dict[str, list[DetSample]] = {}
    for sample in samples:
        groups.setdefault(sample.image_path.stem.split("_")[0], []).append(sample)
    if len(groups) < 2:
        raise ValueError("Need at least two source groups to make a dev split")
    names = sorted(groups)
    random.Random(seed).shuffle(names)
    target = dev_fraction * len(samples)
    chosen, count = set(), 0
    for name in names[:-1]:  # always leave something to train on
        size = len(groups[name])
        if not chosen or count + size <= 1.2 * target:
            chosen.add(name)
            count += size
        if count >= target:
            break
    train = [s for name in sorted(groups) if name not in chosen for s in groups[name]]
    dev = [s for name in sorted(chosen) for s in groups[name]]
    return train, dev


@dataclass
class Sequence:
    name: str
    frame_paths: list[Path]       # index 0 is frame 1
    annotation_path: Path | None  # None when ground truth is unavailable

    def __len__(self) -> int:
        return len(self.frame_paths)

    def ground_truth(self) -> np.ndarray:
        if self.annotation_path is None:
            raise FileNotFoundError(f"No ground truth for sequence {self.name}")
        return read_rows(self.annotation_path, 10)


def load_mot_split(root: str | Path, names: list[str] | None = None) -> list[Sequence]:
    """Load a MOT split directory containing ``sequences/`` and ``annotations/``."""
    root = Path(root)
    sequence_dir = root / "sequences"
    if not sequence_dir.is_dir():
        raise FileNotFoundError(f"{root} must contain sequences/ (see README, 'Data')")
    sequences = []
    for folder in sorted(p for p in sequence_dir.iterdir() if p.is_dir()):
        if names and folder.name not in names:
            continue
        frames = sorted(
            (p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
            key=lambda p: int(p.stem),
        )
        numbers = [int(p.stem) for p in frames]
        if numbers != list(range(1, len(frames) + 1)):
            raise ValueError(f"{folder}: frames must be numbered 1..N without gaps")
        annotation = root / "annotations" / f"{folder.name}.txt"
        sequences.append(Sequence(folder.name, frames, annotation if annotation.is_file() else None))
    if not sequences:
        raise FileNotFoundError(f"No sequences found in {sequence_dir}")
    return sequences
