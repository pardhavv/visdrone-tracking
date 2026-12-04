"""Full-frame and sliced inference."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms
from torchvision.transforms.functional import pil_to_tensor


def tile_origins(length: int, tile: int, overlap: float) -> list[int]:
    """Start offsets covering ``length`` with tiles that overlap by at least ``overlap``."""
    if length <= tile:
        return [0]
    stride = max(int(tile * (1 - overlap)), 1)
    count = int(np.ceil((length - tile) / stride)) + 1
    return [int(round(v)) for v in np.linspace(0, length - tile, count)]


def interior_edge_mask(
    boxes: torch.Tensor, window: tuple[int, int, int, int], width: int, height: int, margin: float = 2.0
) -> torch.Tensor:
    """True for boxes that do not touch a tile edge lying inside the image.

    A box cut by an interior edge is a partial view; the overlapping tile or the
    full-frame pass sees the whole object.
    """
    x0, y0, x1, y1 = window
    keep = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
    if x0 > 0:
        keep &= boxes[:, 0] > margin
    if y0 > 0:
        keep &= boxes[:, 1] > margin
    if x1 < width:
        keep &= boxes[:, 2] < (x1 - x0) - margin
    if y1 < height:
        keep &= boxes[:, 3] < (y1 - y0) - margin
    return keep


class Detector:
    """Wraps a torchvision detector; returns ``(N, 6)`` arrays ``x1 y1 x2 y2 score class``."""

    def __init__(self, model: torch.nn.Module, cfg: dict, device: torch.device):
        self.model = model.eval()
        self.cfg = cfg
        self.device = device

    def _forward(self, images: list[torch.Tensor], short_side: int, long_side: int) -> list[dict]:
        transform = self.model.transform
        previous = transform.min_size, transform.max_size
        transform.min_size, transform.max_size = (short_side,), long_side
        try:
            use_amp = self.cfg["amp"] and self.device.type == "cuda"
            with torch.autocast(self.device.type, enabled=use_amp):
                return self.model(images)
        finally:
            transform.min_size, transform.max_size = previous

    @torch.inference_mode()
    def __call__(self, image: Image.Image) -> np.ndarray:
        cfg = self.cfg
        width, height = image.size
        full = (pil_to_tensor(image).float() / 255.0).to(self.device)
        parts = []

        if cfg["full_frame"]:
            out = self._forward([full], cfg["full_short_side"], cfg["full_long_side"])[0]
            parts.append((out["boxes"], out["scores"], out["labels"]))

        if cfg["sliced"]:
            tile = cfg["tile_size"]
            windows = [
                (x, y, min(x + tile, width), min(y + tile, height))
                for y in tile_origins(height, tile, cfg["tile_overlap"])
                for x in tile_origins(width, tile, cfg["tile_overlap"])
            ]
            target = int(round(tile * cfg["tile_upscale"]))
            step = cfg["tile_batch_size"]
            for start in range(0, len(windows), step):
                chunk = windows[start : start + step]
                crops = [full[:, y0:y1, x0:x1] for x0, y0, x1, y1 in chunk]
                for window, out in zip(chunk, self._forward(crops, target, target)):
                    keep = interior_edge_mask(out["boxes"], window, width, height)
                    offset = out["boxes"].new_tensor([window[0], window[1]] * 2)
                    parts.append((out["boxes"][keep] + offset, out["scores"][keep], out["labels"][keep]))

        if not parts:
            raise ValueError("Enable at least one of inference.full_frame or inference.sliced")
        boxes = torch.cat([p[0] for p in parts]).float()
        scores = torch.cat([p[1] for p in parts]).float()
        labels = torch.cat([p[2] for p in parts])
        keep = batched_nms(boxes, scores, labels, cfg["nms_iou"])[: cfg["max_detections"]]
        result = torch.cat([boxes[keep], scores[keep, None], labels[keep, None].float()], dim=1)
        return result.cpu().numpy().astype(np.float64)
