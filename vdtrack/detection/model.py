"""torchvision Faster R-CNN adapted for dense, small objects."""
from __future__ import annotations

from pathlib import Path

import torch
from torchvision.models import detection as tvd
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import FrozenBatchNorm2d

from vdtrack.constants import NUM_DETECTOR_OUTPUTS

ARCHITECTURES = {
    "resnet50_fpn_v2": (tvd.fasterrcnn_resnet50_fpn_v2, tvd.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1),
    "mobilenet_v3_fpn": (
        tvd.fasterrcnn_mobilenet_v3_large_fpn,
        tvd.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
    ),
}


def freeze_batchnorm_modules(module: torch.nn.Module) -> None:
    """Swap BatchNorm for FrozenBatchNorm in place (matches pretrained MobileNet)."""
    for name, child in module.named_children():
        if isinstance(child, torch.nn.BatchNorm2d):
            setattr(module, name, FrozenBatchNorm2d(child.num_features, eps=child.eps))
        else:
            freeze_batchnorm_modules(child)


def _to_float32(module, inputs, output):
    """Cast head outputs back to float32 under mixed precision.

    torchvision decodes boxes in the dtype of the regression output; half
    precision cannot place a box to within a pixel on a 2000 px frame.
    """
    return tuple([t.float() for t in o] if isinstance(o, list) else o.float() for o in output)


def build_detector(cfg: dict, pretrained: bool | None = None) -> torch.nn.Module:
    """Create the detector described by the ``model`` section of a config.

    ``pretrained`` loads COCO weights. The anchor override keeps the number of
    anchors per location, so the pretrained RPN head still fits.
    """
    name = cfg["architecture"]
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {name!r}; choose from {sorted(ARCHITECTURES)}")
    builder, weights = ARCHITECTURES[name]
    pretrained = cfg.get("pretrained", True) if pretrained is None else pretrained
    kwargs = dict(
        min_size=cfg["input_size"],
        max_size=cfg["max_size"],
        rpn_pre_nms_top_n_train=cfg["rpn_pre_nms_top_n"],
        rpn_pre_nms_top_n_test=cfg["rpn_pre_nms_top_n"],
        rpn_post_nms_top_n_train=cfg["rpn_post_nms_top_n"],
        rpn_post_nms_top_n_test=cfg["rpn_post_nms_top_n"],
        box_detections_per_img=cfg["detections_per_image"],
        box_score_thresh=cfg["score_threshold"],
        box_batch_size_per_image=cfg["roi_batch_size"],
    )
    if name == "mobilenet_v3_fpn":
        kwargs["rpn_score_thresh"] = 0.0
    model = builder(
        weights=weights if pretrained else None,
        weights_backbone=None,
        trainable_backbone_layers=cfg["trainable_backbone_layers"] if pretrained else None,
        **kwargs,
    )
    # MobileNet checkpoints trained from COCO weights use frozen normalisation
    # layers; rebuild the same layout when reloading them without a download.
    if name == "mobilenet_v3_fpn" and cfg.get("pretrained", True) and not pretrained:
        freeze_batchnorm_modules(model.backbone)
    if cfg.get("anchor_sizes"):
        sizes = [int(s) for s in cfg["anchor_sizes"]]
        if len(sizes) != 5:
            raise ValueError("model.anchor_sizes needs exactly five values")
        # ResNet: one size per pyramid level (5 levels). MobileNet: all five sizes on 3 levels.
        per_level = [(s,) for s in sizes] if name == "resnet50_fpn_v2" else [tuple(sizes)] * 3
        model.rpn.anchor_generator = AnchorGenerator(
            tuple(per_level), ((0.5, 1.0, 2.0),) * len(per_level)
        )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_DETECTOR_OUTPUTS)
    model.rpn.head.register_forward_hook(_to_float32)
    model.roi_heads.box_predictor.register_forward_hook(_to_float32)
    return model


def load_detector(checkpoint: str | Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    """Rebuild a trained detector from a checkpoint written by ``train.py``."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_detector(state["config"]["model"], pretrained=False)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state["config"]
