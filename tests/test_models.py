"""Small CPU checks of the neural components (no weight downloads)."""
import numpy as np
import pytest
import torch
from PIL import Image

from vdtrack.detection import train as training
from vdtrack.detection.inference import Detector
from vdtrack.detection.model import build_detector, load_detector
from vdtrack.detection.train import train
from vdtrack.utils import load_config


def tiny_config(det_root, tmp_path, architecture):
    return load_config("configs/detector.yaml", [
        f"data.det_train={det_root}", f"model.architecture={architecture}", "model.pretrained=false",
        "model.input_size=320", "model.max_size=320", "model.rpn_pre_nms_top_n=100",
        "model.rpn_post_nms_top_n=50", "model.roi_batch_size=32", "train.tile_size=320",
        "train.batch_size=2", "train.accumulate=1", "train.epochs=1", "train.workers=0",
        "train.device=cpu", "train.dev_fraction=0", f"train.output_dir={tmp_path / 'run'}",
        "inference.full_short_side=320", "inference.full_long_side=480", "inference.tile_size=320",
        "inference.tile_upscale=1.0",
    ])


def test_train_resume_reload_and_infer(det_root, tmp_path):
    config = tiny_config(det_root, tmp_path, "mobilenet_v3_fpn")
    config["train"]["epochs"] = 2
    checkpoint = train(config)
    model, saved = load_detector(checkpoint, torch.device("cpu"))
    assert saved["train"]["epochs"] == 2
    detections = Detector(model, config["inference"], torch.device("cpu"))(Image.new("RGB", (640, 400)))
    assert detections.shape[1] == 6 and len(detections) <= 500
    if len(detections):
        assert np.all(detections[:, :4] >= 0)
        assert np.all(detections[:, 2] <= 640) and np.all(detections[:, 3] <= 400)
    assert model.transform.min_size == (320,)  # inference restores the transform


def test_boxes_stay_full_precision_under_autocast(det_root, tmp_path):
    model = build_detector(tiny_config(det_root, tmp_path, "mobilenet_v3_fpn")["model"]).eval()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        output = model([torch.rand(3, 320, 320)])[0]
    assert output["boxes"].dtype == torch.float32


def test_resnet_training_step_and_sliced_inference(det_root, tmp_path):
    config = tiny_config(det_root, tmp_path, "resnet50_fpn_v2")
    config["train"]["limit_images"] = 2
    model, _ = load_detector(train(config), torch.device("cpu"))
    detections = Detector(model, config["inference"], torch.device("cpu"))(Image.new("RGB", (500, 340)))
    assert detections.shape[1] == 6


def test_interrupted_run_resumes_but_a_changed_schedule_is_refused(det_root, tmp_path, monkeypatch):
    config = tiny_config(det_root, tmp_path, "mobilenet_v3_fpn")
    config["train"].update(epochs=2, dev_fraction=0.5, val_interval=1)
    scores = iter([0.4, 0.3])  # the second epoch is worse
    calls = []

    def fake_validate(*args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt  # killed during the second validation
        value = next(scores)
        return {"mAP@0.50": value, "mAP@0.50:0.95": value}

    monkeypatch.setattr(training, "validate", fake_validate)
    with pytest.raises(KeyboardInterrupt):
        train(config)
    run = tmp_path / "run"
    state = torch.load(run / "last.pt", weights_only=True)
    assert state["epoch"] == 2 and state["best_score"] == pytest.approx(0.4)
    assert torch.load(run / "best.pt", weights_only=True)["epoch"] == 1
    assert train(config) == run / "best.pt"  # only the owed validation runs
    assert len(calls) == 3
    final = torch.load(run / "last.pt", weights_only=True)
    assert final["history"][-1]["mAP@0.50:0.95"] == pytest.approx(0.3)
    assert torch.load(run / "best.pt", weights_only=True)["epoch"] == 1

    config["train"]["epochs"] = 5
    with pytest.raises(ValueError, match="train.epochs"):
        train(config)


def test_real_validation_runs_and_selects_a_checkpoint(det_root, tmp_path):
    config = tiny_config(det_root, tmp_path, "mobilenet_v3_fpn")
    config["train"].update(dev_fraction=0.5, val_interval=1)
    assert train(config).name == "best.pt"


@pytest.mark.parametrize("architecture", ["resnet50_fpn_v2", "mobilenet_v3_fpn"])
def test_small_anchors_and_class_count(det_root, tmp_path, architecture):
    model = build_detector(tiny_config(det_root, tmp_path, architecture)["model"])
    assert model.roi_heads.box_predictor.cls_score.out_features == 11
    assert min(min(s) for s in model.rpn.anchor_generator.sizes) == 8
