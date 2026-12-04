"""Identity crops cut from VisDrone-MOT ground truth."""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import ColorJitter, RandomErasing

from vdtrack.constants import MOT_EVAL_CLASSES
from vdtrack.data.visdrone import load_mot_split
from vdtrack.reid.model import crop_tensor


def build_crops(
    mot_root: str | Path, output: str | Path, frame_stride: int = 5, min_side: int = 12
) -> list[tuple[str, str]]:
    """Save crops to ``output/<sequence>/<id>/<frame>.jpg``; heavy occlusion is skipped."""
    output = Path(output)
    done = output / ".complete"
    if not done.is_file():
        for sequence in load_mot_split(mot_root):
            gt = sequence.ground_truth()
            keep = ((gt[:, 6] != 0) & (gt[:, 4] >= min_side) & (gt[:, 5] >= min_side)
                    & (gt[:, 9] < 2) & ((gt[:, 0] - 1) % frame_stride == 0))
            gt = gt[keep & np.isin(gt[:, 7], MOT_EVAL_CLASSES)]
            for number in sorted(set(gt[:, 0].astype(int))):
                image = Image.open(sequence.frame_paths[number - 1]).convert("RGB")
                for row in gt[gt[:, 0] == number]:
                    x, y, w, h = row[2:6]
                    box = (max(x, 0), max(y, 0), min(x + w, image.width), min(y + h, image.height))
                    if box[2] - box[0] < min_side or box[3] - box[1] < min_side:
                        continue
                    folder = output / sequence.name / str(int(row[1]))
                    folder.mkdir(parents=True, exist_ok=True)
                    image.crop(tuple(int(v) for v in box)).save(folder / f"{number:07d}.jpg", quality=95)
        output.mkdir(parents=True, exist_ok=True)
        done.touch()
    return [(str(path), f"{path.parent.parent.name}/{path.parent.name}")
            for path in sorted(output.glob("*/*/*.jpg"))]


class CropDataset(Dataset):
    def __init__(self, items: list[tuple[str, str]], label_of: dict[str, int], augment: bool):
        self.items = items
        self.label_of = label_of
        self.augment = augment
        self.colour = ColorJitter(0.3, 0.3, 0.2)
        self.erase = RandomErasing(p=0.5, scale=(0.02, 0.25))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, identity = self.items[index]
        image = Image.open(path).convert("RGB")
        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
            image = self.colour(image)
        tensor = crop_tensor(image)
        if self.augment:
            tensor = self.erase(tensor)
        return tensor, self.label_of[identity]


class IdentitySampler(Sampler):
    """Yield batches of P identities with K crops each (needed for batch-hard triplets)."""

    def __init__(self, items: list[tuple[str, str]], identities: int, per_identity: int):
        self.by_identity = defaultdict(list)
        for index, (_, identity) in enumerate(items):
            self.by_identity[identity].append(index)
        if len(self.by_identity) < identities:
            raise ValueError(f"Need at least {identities} identities, found {len(self.by_identity)}")
        self.identities = identities
        self.per_identity = per_identity

    def __len__(self) -> int:
        return len(self.by_identity) // self.identities

    def __iter__(self):
        names = list(self.by_identity)
        random.shuffle(names)
        for start in range(0, len(self) * self.identities, self.identities):
            batch = []
            for name in names[start : start + self.identities]:
                pool = self.by_identity[name]
                if len(pool) >= self.per_identity:
                    batch += random.sample(pool, self.per_identity)
                else:
                    batch += random.choices(pool, k=self.per_identity)
            yield batch
