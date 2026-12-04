"""Training dataset: scale-jittered random tiles cut from full drone frames.

Resizing a 2000-pixel-wide aerial frame down to a detector's input size shrinks
most objects to a few pixels. Training on tiles keeps them at (or above) their
native resolution while holding memory use constant.
"""
from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import pil_to_tensor

from vdtrack.boxes import area
from vdtrack.data.visdrone import DetSample

FILL_COLOUR = (114, 114, 114)


def mask_regions(image: Image.Image, regions: np.ndarray, keep: np.ndarray) -> Image.Image:
    """Grey out ignored regions without erasing annotated objects inside them."""
    if not len(regions):
        return image
    original = image.copy()
    draw = ImageDraw.Draw(image)
    for region in regions:
        draw.rectangle([float(v) for v in region], fill=FILL_COLOUR)
    for box in keep.astype(int):
        crop = (box[0], box[1], box[2], box[3])
        if crop[2] > crop[0] and crop[3] > crop[1]:
            image.paste(original.crop(crop), crop[:2])
    return image


def crop_boxes(
    boxes: np.ndarray, window: tuple[float, float, float, float], min_visibility: float
) -> tuple[np.ndarray, np.ndarray]:
    """Clip boxes to ``window``; return window-relative boxes and a keep mask."""
    x0, y0, x1, y1 = window
    clipped = boxes.copy()
    clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(x0, x1)
    clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(y0, y1)
    visibility = area(clipped) / np.maximum(area(boxes), 1e-9)
    keep = visibility >= min_visibility
    return clipped[keep] - np.array([x0, y0, x0, y0]), keep


class TiledDetectionDataset(Dataset):
    def __init__(
        self,
        samples: list[DetSample],
        tile_size: int,
        scale_range: tuple[float, float] = (0.8, 1.25),
        tiles_per_image: int = 1,
        min_visibility: float = 0.4,
        object_centred_prob: float = 0.8,
        augment: bool = True,
    ):
        self.samples = samples
        self.tile_size = tile_size
        self.scale_range = scale_range
        self.tiles_per_image = tiles_per_image
        self.min_visibility = min_visibility
        self.object_centred_prob = object_centred_prob
        self.augment = augment
        self.colour = ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02)

    def __len__(self) -> int:
        return len(self.samples) * self.tiles_per_image

    def _window(self, sample: DetSample, width: int, height: int) -> tuple[int, int, int, int]:
        scale = random.uniform(*self.scale_range) if self.augment else 1.0
        side = max(int(round(self.tile_size / scale)), 32)
        w, h = min(side, width), min(side, height)
        if len(sample.boxes) and random.random() < self.object_centred_prob:
            box = sample.boxes[random.randrange(len(sample.boxes))]
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            x0 = int(cx - random.uniform(0.1, 0.9) * w)
            y0 = int(cy - random.uniform(0.1, 0.9) * h)
        else:
            x0 = random.randint(0, width - w)
            y0 = random.randint(0, height - h)
        x0 = min(max(x0, 0), width - w)
        y0 = min(max(y0, 0), height - h)
        return x0, y0, x0 + w, y0 + h

    def __getitem__(self, index: int):
        sample = self.samples[index % len(self.samples)]
        image = Image.open(sample.image_path).convert("RGB")
        image = mask_regions(image, sample.ignore_boxes, sample.boxes)
        window = self._window(sample, *image.size)
        image = image.crop(window)
        boxes, keep = crop_boxes(sample.boxes, window, self.min_visibility)
        labels = sample.labels[keep]

        # Resize so the tile reaches the network at the sampled scale.
        side = window[2] - window[0], window[3] - window[1]
        scale = self.tile_size / max(side)
        new_size = max(int(round(side[0] * scale)), 1), max(int(round(side[1] * scale)), 1)
        image = image.resize(new_size, Image.BILINEAR)
        boxes = boxes * np.array([new_size[0] / side[0], new_size[1] / side[1]] * 2)

        valid = (boxes[:, 2] - boxes[:, 0] >= 2) & (boxes[:, 3] - boxes[:, 1] >= 2)
        boxes, labels = boxes[valid], labels[valid]

        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                boxes = boxes[:, [2, 1, 0, 3]] * np.array([-1, 1, -1, 1]) + np.array(
                    [new_size[0], 0, new_size[0], 0]
                )
            image = self.colour(image)

        tensor = pil_to_tensor(image).float() / 255.0
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
        }
        return tensor, target


def collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
