# Experiment plan

**Question:** what limits small-object detection and multi-object tracking in dense drone
footage, and which changes measurably help?

Rules: tune on the dev split or MOT train, change one thing per experiment, give every
training run its own `train.output_dir`, and touch the val sets only for final numbers.

## Already in the baseline

Check these off before proposing them as improvements: the P2 to P6 feature pyramid
(strides 4 to 64), 8 to 128 px anchors, tile training with scale jitter, flips and colour
jitter, overlapping sliced inference with class-wise NMS, per-class and per-size metrics,
and a confusion table. Network input is 960 px.

## Phase 0: measure the cost

```bash
python -m vdtrack train-det --set train.limit_images=200 train.epochs=1 \
    train.val_max_images=20 train.output_dir=outputs/smoke
```

`outputs/smoke/history.json` records `seconds` and `peak_memory_gb`. The 200-image epoch
is 50 batches. With the default split, a full epoch is about 1,490 batches:

| Schedule | Batches |
|---|---|
| 12 epochs | about 18,000 |
| 24 epochs | about 36,000 |
| 120 epochs | about 178,000 (ten baselines) |

Hours = batches x (seconds / 50) / 3600, plus validation. The first epoch includes start-up
time, so this overestimates slightly; refine it from the first real epoch.

## Phase 1: baseline (B0)

```bash
python -m vdtrack train-det --set train.output_dir=outputs/b0
python -m vdtrack eval-det --checkpoint outputs/b0/best.pt --split dev --output outputs/dev/b0
```

## Phase 2: no retraining needed (dev split)

Reuse B0 and change one inference setting per run, each with its own `--output`.

| ID | Setting | Question |
|---|---|---|
| I1 | `inference.sliced=false` | What does slicing buy, at what speed? |
| I2 | `inference.full_frame=false` | Does the full-frame pass still matter? |
| I3 | `inference.tile_upscale=1.0` and `2.0` | How much does resolution matter? |
| I4 | `inference.nms_iou=0.45` and `0.65` | Is NMS removing crowded objects? |

## Phase 3: training changes (12 epochs each, compared with B0)

| ID | `--set` | Question |
|---|---|---|
| T1 | `train.epochs=24` | Is B0 undertrained? |
| T2 | `model.anchor_sizes=[32,64,128,256,512]` | How much do small anchors contribute? |
| T3 | `train.scale_range=[0.4,1.2]` | Does wider scale variation help? |
| T4 | `model.input_size=1280 train.batch_size=2 train.accumulate=4` | Is resolution the limit? |

* Judge by dev mAP@0.50:0.95 **and** small-object AP.
* Repeat B0 once with `train.seed=1` (the dev images stay the same, set by
  `train.split_seed`). The gap between the two is a rough guide to noise; do not read much
  into gains smaller than that.
* T4 changes batch grouping as well as resolution; say so when reporting it.
* Go beyond 24 epochs only if T1 clearly beats B0.

## Phase 4: tracking

1. Oracle run, to see how much is left to gain from association alone.
2. Preset ablation with one fixed detector checkpoint.
3. Threshold tuning on MOT train sequences, writing to a separate folder:

```bash
python -m vdtrack download mot-train
python -m vdtrack detect --checkpoint outputs/b0/best.pt \
    --mot-root data/VisDrone2019-MOT-train --sequences <a few sequence names>
python -m vdtrack track --presets full --mot-root data/VisDrone2019-MOT-train \
    --sequences <the same names> --set base.high_threshold=0.4 --output outputs/tune
```

Try association thresholds and track memory before Kalman noise. Train ReID only if the
results show identity errors that motion cannot fix.

## Phase 5: final numbers

Combine only the changes that helped, train once, then evaluate DET val and MOT val.
Report HOTA, MOTA, IDF1, IDSW, precision and recall, with speed and memory.

## Caveat on DET val

In a check of the filename prefixes, 24 of the 76 prefixes in DET val also occur in DET
train. If a prefix identifies source footage, val is not fully independent of train, and
dev scores (prefix-disjoint) may be lower than val scores.
