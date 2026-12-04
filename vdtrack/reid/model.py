"""Compact appearance model: ResNet-18 backbone with a BNNeck embedding head."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms.functional import normalize, pil_to_tensor

CROP_SIZE = (128, 128)  # one square input serves both pedestrians and vehicles
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ReIDNet(nn.Module):
    def __init__(self, num_identities: int, embedding: int = 256, pretrained: bool = True):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        backbone.layer4[0].conv1.stride = (1, 1)  # keep spatial detail for tiny crops
        backbone.layer4[0].downsample[0].stride = (1, 1)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])
        self.reduce = nn.Linear(512, embedding)
        self.neck = nn.BatchNorm1d(embedding)
        self.classifier = nn.Linear(embedding, num_identities, bias=False)

    def forward(self, x: torch.Tensor):
        pooled = self.backbone(x).mean(dim=(2, 3))
        feature = self.reduce(pooled)
        necked = self.neck(feature)
        if self.training:
            return feature, self.classifier(necked)
        return F.normalize(necked, dim=1)


def crop_tensor(image: Image.Image) -> torch.Tensor:
    resized = image.resize(CROP_SIZE[::-1], Image.BILINEAR)
    return normalize(pil_to_tensor(resized).float() / 255.0, MEAN, STD)


class Extractor:
    """Compute one embedding per detection, cached per sequence and checkpoint."""

    def __init__(self, checkpoint: str | Path, device: torch.device, batch_size: int = 256):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = ReIDNet(state["num_identities"], state["embedding"], pretrained=False)
        model.load_state_dict(state["model"])
        self.model = model.to(device).eval()
        self.embedding = state["embedding"]
        self.device = device
        self.batch_size = batch_size
        self.tag = f"{Path(checkpoint).stem}-{Path(checkpoint).stat().st_mtime_ns}"

    @torch.inference_mode()
    def embed(self, crops: list[torch.Tensor]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.embedding), dtype=np.float32)
        batches = [self.model(torch.stack(crops[i : i + self.batch_size]).to(self.device)).cpu()
                   for i in range(0, len(crops), self.batch_size)]
        return torch.cat(batches).numpy()

    def cached(self, sequence, detections: np.ndarray, directory: Path) -> np.ndarray:
        """Embeddings aligned with the rows of ``detections`` (frame, x1, y1, x2, y2, ...)."""
        path = directory / f"{sequence.name}.{self.tag}.reid.npy"
        if path.is_file():
            features = np.load(path)
            if len(features) == len(detections):
                return features
        features = np.zeros((len(detections), self.embedding), dtype=np.float32)
        for number, frame_path in enumerate(sequence.frame_paths, start=1):
            index = np.flatnonzero(detections[:, 0] == number)
            if not len(index):
                continue
            image = Image.open(frame_path).convert("RGB")
            crops = []
            for x1, y1, x2, y2 in detections[index, 1:5]:
                left, top = max(int(x1), 0), max(int(y1), 0)
                right = min(max(int(np.ceil(x2)), left + 1), image.width)
                bottom = min(max(int(np.ceil(y2)), top + 1), image.height)
                crops.append(crop_tensor(image.crop((min(left, right - 1), min(top, bottom - 1),
                                                     right, bottom))))
            features[index] = self.embed(crops)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(path, features)
        return features
