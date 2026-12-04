# What limits performance

All numbers come from `docs/RESULTS.md` (untuned tracker) and `docs/RESULTS_TUNED.md` (tuned
tracker), on VisDrone-DET val and VisDrone-MOT val. Tracking numbers are pooled over all
detections unless stated. One training run and one seed, so differences of about one point
are not meaningful.

## 1. Detection or association?

| Run (MOT val) | HOTA | DetA | AssA | MOTA | IDSW |
|---|---|---|---|---|---|
| Ground-truth boxes, `gmc` | 97.87 | 99.36 | 96.40 | 99.30 | 86 |
| Detector, tuned thresholds, `gmc` | 49.28 | 39.29 | 63.85 | 28.28 | 178 |
| Detector, initial thresholds, `gmc` | 39.67 | 27.41 | 59.47 | -50.51 | 860 |

With perfect boxes the tracker is nearly perfect, so **detection is the main limit**: detection
accuracy (DetA) falls from 99 to 39, and association accuracy (AssA) also falls, from 96 to 64,
because missing and spurious boxes break tracks. The same metric code scores ground truth at
97 to 99, so the evaluation pipeline is sound. The ground-truth run is optimistic: it includes
tiny or fully hidden objects that no real detector would find.

## 2. Tracker thresholds were the biggest single gain

The first tracker settings accepted detections down to confidence 0.1, so more than half of the
output boxes were false positives (precision 38%, MOTA -50). Raising the thresholds, tuned on
six MOT test-dev sequences, not on val:

| high / new-track / low | HOTA | MOTA | IDF1 | IDSW |
|---|---|---|---|---|
| 0.5 / 0.6 / 0.1 (initial) | 43.2 | 19.6 | 51.0 | 1780 |
| 0.8 / 0.85 / 0.4 | 48.3 | 42.1 | 60.5 | 832 |
| 0.85 / 0.9 / 0.5 | 48.9 | 45.1 | 61.3 | 728 |
| **0.9 / 0.93 / 0.5 (chosen)** | 48.9 | 46.9 | 62.1 | 586 |
| 0.93 / 0.95 / 0.6 | 48.5 | 47.9 | 61.8 | 522 |
| 0.96 / 0.97 / 0.7 | 47.2 | 47.4 | 61.2 | 395 |

(`gmc` preset, test-dev.) HOTA peaks near 0.85 to 0.9 and then falls as real objects are
dropped. Test-dev HOTA (48.9) and val HOTA (49.3) agree, which suggests the choice did not
overfit. Thresholds were tuned on the `gmc` preset and applied to all presets, so `sort` in
particular might do better with its own.

## 3. Tracker ideas, one at a time (tuned thresholds, MOT val)

| Preset | Adds | HOTA | AssA | MOTA | IDSW | Precision | Recall |
|---|---|---|---|---|---|---|---|
| `sort` | one association stage | 43.91 | 53.27 | 33.44 | 870 | 71.69 | 57.26 |
| `memory` | keep lost tracks 30 frames | 45.25 | 55.85 | 32.96 | 654 | 70.14 | 58.98 |
| `bytetrack` | low-score second stage | 46.58 | 57.82 | 29.44 | 645 | 65.40 | 64.40 |
| `gmc` | camera motion compensation | 49.28 | 63.85 | 28.28 | 178 | 63.60 | 66.69 |
| `full` | vehicle class grouping | 49.35 | 63.88 | 28.24 | 176 | 63.50 | 66.97 |

* **Camera motion compensation is the largest tracker gain:** ID switches fall from 645 to 178
  and AssA rises about 6 points. With ground-truth boxes it lifts HOTA from 92.2 (`memory`) to
  97.9. A drone's own movement shifts every box, which a constant-velocity model cannot absorb.
* **Memory and the low-score stage each add 1 to 1.5 HOTA** by recovering recall, **but they
  lower MOTA and precision**, because they also keep wrong boxes. HOTA and MOTA disagree on
  which preset is best (`full` leads HOTA, `sort` leads MOTA); say which metric you optimise.
* **Class grouping did nothing measurable:** `full` and `gmc` are within noise, and `gmc` is
  slightly ahead before tuning. It adds complexity, so `gmc` is the default.

## 4. Ideas that did not help

| Preset | HOTA | IDSW | Verdict |
|---|---|---|---|
| `full` | 49.35 | 176 | reference |
| `buffered` (buffered IoU) | 48.46 | 211 | worse: more wrong matches |
| `offline` (interpolation, short-track removal) | 49.33 | 152 | same HOTA, lower MOTA (26.94), uses future frames |

## 5. What limits the detector (DET val, best-F1 operating point)

| Factor | Evidence |
|---|---|
| Small objects | 31% of objects are under 16 px, and only 55.8% of them are even localised, against 94.0% for objects over 96 px. Small-object AP is 25.7 against 57.6 for large |
| Occlusion | Localised recall is 81.9% unoccluded, 68.2% partly occluded and 48.1% heavily occluded |
| Similar classes | 28% of vans are labelled as cars (555 of 1,973). Pedestrian and people, and motor and bicycle, are also swapped |
| Rare classes | Awning-tricycle recall is 9.9% and tricycle 24.1% (AP50 26.9 and 43.0) |

Rare classes are not scored in tracking, but pedestrian and people confusion matters there:
people boxes labelled pedestrian become false positives, because only pedestrian is evaluated.

## 5b. What sliced inference buys (dev split, 526 held-out DET train images)

Same checkpoint, only `inference.sliced` changed.

| Inference | mAP@0.50 | mAP@0.50:0.95 | mAR@0.50:0.95 | Small AP | Medium AP | Large AP | Speed |
|---|---|---|---|---|---|---|---|
| Full frame only | 54.42 | 30.37 | 47.85 | 21.2 | 40.6 | 50.4 | 10.85 images/s |
| Full frame + slicing (tile upscale 1.5, default) | 58.24 | 33.06 | 50.81 | 24.0 | 43.2 | 49.3 | 2.55 images/s |
| Full frame + slicing (tile upscale 2.0) | 58.71 | 33.35 | 51.18 | 24.8 | 43.4 | 49.6 | 2.00 images/s |

Slicing adds 2.7 mAP (3.8 at IoU 0.50) and about 3 points of recall, mostly for small and
medium objects, at **4.3 times the inference time**. Large-object AP is 1.1 points lower with
slicing; I have not investigated why. The largest per-class gain is bus (AP 44.2 to 51.1),
and pedestrian gains 2.0. Slicing is worth it for accuracy but not for real-time use.

Feeding the tiles to the network at 2.0 times instead of 1.5 times their size adds only 0.3 mAP
(0.8 small-object AP) for a 22% slowdown, which is within the noise of one run on 526 images, so
1.5 stays the default. A likely reason is that training used tile scales up to 1.5 times, so
higher upscaling at inference is outside what the model saw; testing that would need a training
run with a wider scale range (`train.scale_range`), which I have not done.

## 6. Where tracking is weakest

* **By class** (tuned `gmc`): bus recall is 32% and van recall is 36%, while their precision is
  98% and 84%. Their detections are accurate but too few. A single global score threshold of 0.9
  is probably too strict for them (untested): per-class thresholds are the natural next step.
* **By sequence:** `uav0000117` and `uav0000182` have precision near 50% (MOTA -6.0 and 2.8), and
  `uav0000268` recall near 45%. I have not looked at these videos, so the causes are open.
  `uav0000305` and `uav0000137` score best (HOTA 61 and 59).

## 7. Status of the planned hypotheses

| # | Hypothesis | Result |
|---|---|---|
| 1 | Small objects account for most misses | Supported |
| 2 | Occlusion sharply lowers recall | Supported |
| 3 | Similar classes are confused | Supported (van to car most) |
| 4 | Rare classes have low AP | Partly: bus has 247 examples and 73.8 AP50, so count alone is not the cause |
| 5 | Camera motion causes identity switches | Supported, the largest tracker effect |
| 6 | Low-score detections help through occlusion | Supported for HOTA, at a cost to MOTA |
| 7 | Class flicker fragments vehicle tracks | Not supported |
| 8 | Buffered IoU helps small fast objects | Not supported |
| 9 | Appearance adds little on tiny crops | Not tested: no ReID model was trained |
| 10 | Slicing buys recall at a speed cost | Supported: +2.7 mAP and +3.0 mAR for 4.3 times the inference time |

## Summary

**What worked:** camera motion compensation; stricter score thresholds, tuned on separate data
(HOTA 39.7 to 49.3, MOTA -50.5 to 28.3, ID switches 860 to 178); keeping lost tracks and using
low-score detections to raise recall.

**What did not:** buffered IoU, vehicle class grouping and offline interpolation. The last of
these changes MOTA for no HOTA gain.

**Main limit:** the detector. DetA is 39 against 99 with perfect boxes, driven by small,
occluded and confusable objects. **Next steps, in order:** per-class score thresholds; then a longer, wider-scale or higher-resolution
detector run, judged on the dev split and small-object AP. Train the ReID model only if
identity errors remain after detection improves.

## Caveats

* One training run and one seed; thresholds tuned on six test-dev sequences.
* The slicing comparison uses the dev split (held out of training), not DET val.
* Metrics come from Python implementations of the VisDrone protocol, so they can differ from
  the MATLAB toolkits and are not leaderboard numbers.
* 24 of the 76 filename prefixes in DET val also occur in DET train, so detection scores may be
  slightly optimistic.
* `offline` uses future frames and is not comparable with the online presets.
* Association speed excludes detection, camera motion and embedding time.
