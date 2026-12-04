# Multi-object tracking from drone video (VisDrone)

A tracking-by-detection pipeline for small, dense objects filmed from a moving drone:
a fine-tuned **torchvision Faster R-CNN** detector and a **ByteTrack-style tracker with
camera motion compensation**, both evaluated with reference metric code.

No Ultralytics, Roboflow or other all-in-one detection frameworks are used.

## What is in here

| Stage | Implementation |
|---|---|
| Detector | Faster R-CNN (ResNet-50 FPN v2), small anchors, tile-based training, sliced inference |
| Tracker | Kalman filter, two-stage association, sparse-optical-flow camera compensation, vehicle class voting, optional buffered IoU |
| ReID (optional) | ResNet-18 + BNNeck, identity + batch-hard triplet loss |
| Detection metrics | `pycocotools`: precision, recall, mAP and mAR at 0.50 and 0.50:0.95 |
| Tracking metrics | [TrackEval](https://github.com/JonathonLuiten/TrackEval): HOTA, MOTA, IDSW, IDF1, precision, recall |
| Diagnostics | recall by size and occlusion, class confusions, tracker ablation, ground-truth-detection oracle |

## Results

One training run (12 epochs, one seed) on a Quadro RTX 5000. Full tables, including per-class
and per-sequence results, are in [docs/RESULTS.md](docs/RESULTS.md) (untuned tracker) and
[docs/RESULTS_TUNED.md](docs/RESULTS_TUNED.md).

**Detection, VisDrone-DET val (548 images)**

| Precision | Recall | mAP@0.50 | mAP@0.50:0.95 | mAR@0.50 | mAR@0.50:0.95 |
|---|---|---|---|---|---|
| 76.81 | 66.49 | 58.26 | 33.12 | 84.57 | 51.47 |

Precision and recall are at IoU 0.5 and confidence 0.64 (best F1 on this split). Inference,
with slicing, ran at 2.68 images/s using 1.5 GB of GPU memory. On a held-out dev split,
slicing adds 2.7 mAP over full-frame inference at 4.3 times the inference time.

**Tracking, VisDrone-MOT val (7 sequences, pooled), `gmc` preset**

| Tracker thresholds | HOTA | MOTA | IDF1 | IDSW | Precision | Recall |
|---|---|---|---|---|---|---|
| Initial defaults | 39.67 | -50.51 | 44.44 | 860 | 37.81 | 76.45 |
| Tuned on test-dev | 49.28 | 28.28 | 61.09 | 178 | 63.60 | 66.69 |
| Ground-truth boxes (upper bound) | 97.87 | 99.30 | 97.77 | 86 | 100.00 | 99.42 |

The detector, not the tracker, is the bottleneck: with perfect boxes the same tracker reaches
97.9 HOTA. Tracker thresholds were tuned on six MOT test-dev sequences, and validation was run
once with the chosen values. See [docs/ANALYSIS.md](docs/ANALYSIS.md) for what worked, what did
not and why.

Caveats: single seed; metrics come from Python implementations of the VisDrone protocol, not
the MATLAB toolkits; 24 of the 76 filename prefixes in DET val also occur in DET train, so
detection scores may be slightly optimistic. Not yet run: the ReID model.

## Setup

Python 3.10 or newer. A GPU is needed for detector training; tracking and metrics run on CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

## Data

```bash
python -m vdtrack download det-train det-val mot-val
python -m vdtrack download mot-train        # only for the ReID model (7.5 GB)
```

Google Drive sometimes refuses automated downloads. In that case fetch the zips from the
[VisDrone repository](https://github.com/VisDrone/VisDrone-Dataset) and extract them to:

```
data/
├── VisDrone2019-DET-train/{images,annotations}
├── VisDrone2019-DET-val/{images,annotations}
└── VisDrone2019-MOT-val/{sequences,annotations}
```

## Run

```bash
# 1. Fine-tune the detector (re-run the same command to resume after an interruption).
#    best.pt is chosen on a dev split held out of DET train, so DET val stays untouched.
python -m vdtrack train-det

# 2. Detection metrics and error breakdown
python -m vdtrack eval-det --checkpoint outputs/detector/best.pt

# 3. Detect once on the MOT sequences (cached)
python -m vdtrack detect --checkpoint outputs/detector/best.pt

# 4. Compare tracker variants on the cached detections (no GPU needed)
python -m vdtrack track --presets sort memory bytetrack gmc full buffered offline

# 5. Upper bound: the same trackers on ground-truth boxes (unaffected by score thresholds)
python -m vdtrack track --source oracle --presets sort memory gmc full buffered

# 6. Report and video
python -m vdtrack report
python -m vdtrack visualize --sequence <sequence-name> --run model-full
```

Optional appearance model:

```bash
python -m vdtrack train-reid
python -m vdtrack track --presets full reid --reid outputs/reid/reid.pt
```

Any setting can be overridden, for example:

```bash
python -m vdtrack train-det --set train.batch_size=2 train.accumulate=4          # less GPU memory
python -m vdtrack train-det --set train.limit_images=32 train.epochs=1 \
    train.output_dir=outputs/smoke                                              # quick smoke test
```

No local GPU? `notebooks/run_on_gpu.ipynb` runs the same commands on a free hosted GPU.

## Tracker presets

Each preset adds one idea to the one before it, so the table of results doubles as an ablation.

| Preset | Adds |
|---|---|
| `sort` | one association stage, tracks dropped after one missed frame |
| `memory` | lost tracks kept for 30 frames |
| `bytetrack` | second association with low-confidence detections |
| `gmc` | camera motion compensation |
| `full` | car, van, truck and bus may match each other; label by weighted vote |
| `buffered` | `full` + buffered IoU |
| `reid` | `full` + appearance embeddings |
| `offline` | `full` + gap interpolation and short-track removal (uses future frames) |

`sort` is SORT-*style*: it shares this project's Kalman model and track lifecycle, so it is
not a reproduction of the original SORT code. In oracle mode all scores are 1, so
`bytetrack` equals `memory` by construction.

## Evaluation protocol

* **Detection:** ten classes; ground truth and predictions at least half inside ignored
  regions are removed; up to 500 detections per image. Precision and recall are quoted at
  the confidence with the best F1 on the evaluated split (a fixed 0.5 point is saved too).
* **Tracking:** pedestrian, car, van, truck and bus, as in the official MOT toolkit;
  matching within class; same ignored-region rule. Both pooled and class-averaged
  summaries are reported.
* These are Python implementations of the protocol, so scores may differ slightly from
  the MATLAB toolkits and should not be presented as leaderboard numbers.
* Thresholds in `configs/tracker.yaml` are starting values. Tune them on MOT train or
  test-dev; choosing them on val and then reporting val inflates the result.

## Layout

```
configs/            detector, tracker and ReID settings
vdtrack/
  data/             parsers, tiled dataset, download
  detection/        model, training, sliced inference, pycocotools evaluation
  tracking/         Kalman filter, camera motion, matching, tracker, presets
  reid/             appearance model
  evaluation/       TrackEval wrapper
  analysis/         error breakdowns and report
  cli.py            `python -m vdtrack ...`
tests/              unit tests on synthetic data
docs/               design decisions and analysis guide
```

## Documentation

* [Design decisions and trade-offs](docs/DESIGN.md)
* [What limits performance, and how to test it](docs/ANALYSIS.md)
* [Experiment plan](docs/ROADMAP.md)

## Citation

```bibtex
@article{zhu2021detection,
  title={Detection and tracking meet drones challenge},
  author={Zhu, Pengfei and Wen, Longyin and Du, Dawei and Bian, Xiao and Fan, Heng and Hu, Qinghua and Ling, Haibin},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume={44}, number={11}, pages={7380--7399}, year={2021}, publisher={IEEE}
}
```
