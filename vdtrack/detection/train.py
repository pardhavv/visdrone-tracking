"""Detector fine-tuning with warm-up, cosine decay, mixed precision and resume."""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from vdtrack.data.dataset import TiledDetectionDataset, collate
from vdtrack.data.visdrone import load_det_split, split_train_dev
from vdtrack.detection.evaluate import evaluate_detections
from vdtrack.detection.inference import Detector
from vdtrack.detection.model import build_detector
from vdtrack.utils import pick_device, save_json, seed_everything


def lr_factor(step: int, total: int, warmup: int, floor: float = 0.01) -> float:
    if step < warmup:
        return 0.001 + 0.999 * step / max(warmup, 1)
    progress = min((step - warmup) / max(total - warmup, 1), 1.0)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def parameter_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """No weight decay on biases and normalisation weights."""
    decay, plain = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (plain if parameter.ndim <= 1 else decay).append(parameter)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": plain, "weight_decay": 0.0}]


# Settings that define the data, model or learning-rate schedule of a run.
RUN_KEYS = ("epochs", "batch_size", "accumulate", "lr", "weight_decay", "warmup_steps", "seed",
            "tile_size", "scale_range", "tiles_per_image", "limit_images", "dev_fraction", "split_seed")


def check_resumable(saved: dict, current: dict) -> None:
    """Refuse to continue a checkpoint under a different schedule or model.

    A cosine schedule is laid out over a fixed number of steps; changing the
    epoch count or batch size halfway silently distorts it.
    """
    changed = [f"train.{k}: {saved['train'].get(k)} -> {current['train'].get(k)}"
               for k in RUN_KEYS if saved["train"].get(k) != current["train"].get(k)]
    if saved["model"] != current["model"]:
        changed.append("model section")
    if changed:
        raise ValueError(
            "Cannot resume, settings differ from the checkpoint:\n  " + "\n  ".join(changed)
            + "\nRestore them, or start a new run with a new train.output_dir (or --fresh).")


def save_checkpoint(checkpoint: dict, path: Path) -> None:
    """Atomic write: a killed process cannot leave a corrupt file behind."""
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def validate(model, config: dict, samples: list, device) -> dict:
    """Detection metrics on the dev split, using the real inference settings."""
    detector = Detector(model, config["inference"], device)
    predictions = {s.image_path.name: detector(Image.open(s.image_path).convert("RGB"))
                   for s in samples}
    if not any(len(p) for p in predictions.values()):
        return {"mAP@0.50": 0.0, "mAP@0.50:0.95": 0.0}
    overall = evaluate_detections(samples, predictions)["overall"]
    return {k: overall[k] for k in ("mAP@0.50", "mAP@0.50:0.95")}


def train(config: dict, resume: bool = True) -> Path:
    cfg = config["train"]
    seed_everything(cfg["seed"])
    device = pick_device(cfg["device"])
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)

    samples, dev = split_train_dev(load_det_split(config["data"]["det_train"]),
                                   cfg["dev_fraction"], cfg["split_seed"])
    if cfg["limit_images"]:
        samples = samples[: cfg["limit_images"]]
    dev = dev[:: max(len(dev) // cfg["val_max_images"], 1)][: cfg["val_max_images"]] if dev else []
    dataset = TiledDetectionDataset(
        samples,
        tile_size=cfg["tile_size"],
        scale_range=tuple(cfg["scale_range"]),
        tiles_per_image=cfg["tiles_per_image"],
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["workers"],
        collate_fn=collate,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) >= cfg["batch_size"],
    )

    model = build_detector(config["model"]).to(device)
    optimizer = torch.optim.SGD(
        parameter_groups(model, cfg["weight_decay"]), lr=cfg["lr"], momentum=0.9, nesterov=True
    )
    accumulate = cfg["accumulate"]
    steps_per_epoch = math.ceil(len(loader) / accumulate)
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup = min(cfg["warmup_steps"], total_steps // 5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, total_steps, warmup))
    use_amp = cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, history, best_score = 0, [], -1.0
    last, best = output / "last.pt", output / "best.pt"
    if not resume:
        best.unlink(missing_ok=True)  # never carry a winner over from an older run
    if resume and last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        check_resumable(state["config"], config)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, history = state["epoch"], state["history"]
        best_score = state.get("best_score", -1.0)
        print(f"Resumed from {last} after epoch {start_epoch}")

    print(f"Training on {device}: {len(samples)} images, {len(loader)} batches/epoch, {total_steps} steps; "
          f"{len(dev)} dev images for checkpoint selection")
    def is_due(epoch: int) -> bool:
        return bool(dev) and (epoch % cfg["val_interval"] == 0 or epoch == cfg["epochs"])

    def select_best(checkpoint: dict) -> None:
        """Validate the weights in ``model`` and keep them if they are the best so far."""
        nonlocal best_score
        record = checkpoint["history"][-1]
        record.update(validate(model, config, dev, device))
        score = record["mAP@0.50:0.95"]
        print(f"dev mAP@0.50 {record['mAP@0.50']:.4f}  mAP@0.50:0.95 {score:.4f}")
        if score > best_score:
            best_score = checkpoint["best_score"] = score
            save_checkpoint(checkpoint, best)
            print(f"new best checkpoint: {best}")
        save_checkpoint(checkpoint, last)
        save_json(checkpoint["history"], output / "history.json")

    # A run killed during validation still owes that epoch a score.
    if history and is_due(start_epoch) and "mAP@0.50:0.95" not in history[-1]:
        select_best(state)

    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        if cfg["freeze_bn"]:  # small batches make running statistics unreliable
            for module in model.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.eval()
        totals: dict[str, float] = {}
        began = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        for i, (images, targets) in enumerate(loader):
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.autocast(device.type, enabled=use_amp):
                losses = model(images, targets)
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}, batch {i}: {losses}")
            # The final group of an epoch may hold fewer than ``accumulate`` batches.
            group = min(accumulate, len(loader) - (i // accumulate) * accumulate)
            scaler.scale(loss / group).backward()
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + value.item()
            if (i + 1) % accumulate == 0 or i + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad_norm"])
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= previous_scale:  # step was not skipped by AMP
                    scheduler.step()
            if (i + 1) % cfg["log_every"] == 0:
                mean = sum(totals.values()) / (i + 1)
                print(f"epoch {epoch + 1} [{i + 1}/{len(loader)}] loss {mean:.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e}")

        record = {k: v / len(loader) for k, v in totals.items()}
        record.update(epoch=epoch + 1, loss=sum(record.values()), seconds=time.time() - began)
        if device.type == "cuda":
            record["peak_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1024**3
        history.append(record)
        print(f"epoch {epoch + 1}/{cfg['epochs']} done: loss {record['loss']:.4f} ({record['seconds']:.0f}s)")
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch + 1,
            "history": history,
            "best_score": best_score,
            "config": config,
        }
        save_checkpoint(checkpoint, last)  # saved first, so a failed validation loses nothing

        save_json(history, output / "history.json")
        if is_due(epoch + 1):
            select_best(checkpoint)
    return best if best.is_file() else last
