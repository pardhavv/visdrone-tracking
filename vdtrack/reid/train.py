"""ReID fine-tuning: identity cross-entropy plus batch-hard triplet loss."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from vdtrack.reid.data import CropDataset, IdentitySampler, build_crops
from vdtrack.reid.model import ReIDNet
from vdtrack.utils import pick_device, save_json, seed_everything


def batch_hard_triplet(features: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    distance = torch.cdist(features.float(), features.float())
    same = labels[:, None] == labels[None, :]
    hardest_positive = distance.masked_fill(~same, float("-inf")).max(dim=1).values
    hardest_negative = distance.masked_fill(same, float("inf")).min(dim=1).values
    return F.relu(hardest_positive - hardest_negative + margin).mean()


@torch.inference_mode()
def rank1_accuracy(model, items: list, device, batch_size: int = 256) -> float:
    """Query each identity's last crop against a gallery of all other crops."""
    names = [identity for _, identity in items]
    labels = {name: i for i, name in enumerate(sorted(set(names)))}
    loader = DataLoader(CropDataset(items, labels, augment=False), batch_size=batch_size)
    model.eval()
    batches = [(model(x.to(device)).cpu(), y) for x, y in loader]
    features = torch.cat([f for f, _ in batches])
    targets = torch.cat([y for _, y in batches])
    last = {int(label): i for i, label in enumerate(targets)}
    counts = torch.bincount(targets)
    queries = torch.tensor([i for label, i in last.items() if counts[label] > 1])
    if not len(queries):
        return float("nan")
    scores = features[queries] @ features.T
    scores[torch.arange(len(queries)), queries] = float("-inf")
    return float((targets[scores.argmax(dim=1)] == targets[queries]).float().mean())


def train(config: dict) -> Path:
    cfg = config["reid"]
    seed_everything(cfg["seed"])
    device = pick_device(cfg["device"])
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    items = build_crops(cfg["mot_train"], cfg["crop_dir"], cfg["frame_stride"])

    # Hold out whole sequences so validation identities and scenes are unseen.
    sequences = sorted({identity.split("/")[0] for _, identity in items})
    held_out = set(sequences[-cfg["holdout_sequences"] :]) if cfg["holdout_sequences"] else set()
    training = [x for x in items if x[1].split("/")[0] not in held_out]
    validation = [x for x in items if x[1].split("/")[0] in held_out]
    label_of = {name: i for i, name in enumerate(sorted({identity for _, identity in training}))}

    sampler = IdentitySampler(training, cfg["identities_per_batch"], cfg["crops_per_identity"])
    loader = DataLoader(CropDataset(training, label_of, augment=True), batch_sampler=sampler,
                        num_workers=cfg["workers"], pin_memory=device.type == "cuda")
    model = ReIDNet(len(label_of), cfg["embedding"], cfg["pretrained"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, cfg["lr"], total_steps=max(len(loader) * cfg["epochs"], 2), pct_start=0.15)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, checkpoint = [], output / "reid.pt"
    for epoch in range(cfg["epochs"]):
        model.train()
        total = 0.0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device.type, enabled=use_amp):
                features, logits = model(images)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
                loss = loss + batch_hard_triplet(features, labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
        record = {"epoch": epoch + 1, "loss": total / len(loader)}
        if validation:
            record["val_rank1"] = rank1_accuracy(model, validation, device)
        history.append(record)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()))
        torch.save({"model": model.state_dict(), "num_identities": len(label_of),
                    "embedding": cfg["embedding"]}, checkpoint)
        save_json(history, output / "history.json")
    return checkpoint
