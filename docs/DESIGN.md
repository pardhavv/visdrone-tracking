# Design decisions

Each entry gives the choice, the reason, and what it costs.

## Detector

**Faster R-CNN, ResNet-50 FPN v2 (torchvision).**
BSD-licensed, COCO-pretrained and readable. A two-stage detector with a stride-4 pyramid
level suits tiny objects. *Cost:* slower than modern one-stage or transformer detectors;
this pipeline is not real time at these resolutions. A MobileNet variant is available for
quick experiments.

**Anchors of 8, 16, 32, 64, 128 px instead of 32 to 512.**
Many VisDrone objects are smaller than the smallest default anchor, so they would get few
or no positive anchors. The number of anchors per location is unchanged, which lets the
pretrained RPN weights load. *Cost:* those weights were learned for other sizes and must
adapt; objects much larger than 128 px rely on box regression.

**Train on 640 px tiles, fed to the network at 960 px.**
Shrinking a whole frame destroys small objects, and full resolution does not fit a 16 GB
GPU with a useful batch size. Tiles are scale-jittered and usually centred on an object.
*Cost:* less scene context; large objects are sometimes cut (boxes under 40 % visible are
dropped, which leaves a few unlabelled fragments in the tile).

**Sliced plus full-frame inference.**
Tiles recover small objects; the full frame catches large ones. Boxes cut by an interior
tile edge are discarded before class-wise NMS. *Cost:* several forward passes per frame.
Disable with `inference.sliced=false` and report both to quantify the trade.

**500 detections per image, more RPN proposals.**
One validation image holds 317 annotated objects, so COCO's cap of 100 would limit recall.

**Frozen batch-norm statistics.**
Batches of four give noisy statistics; keeping the COCO values is more stable.

**Ignored regions greyed out during training.**
They contain real, unlabelled objects that would otherwise be learned as background.

**Checkpoint selection on a dev split held out of DET train.**
Choosing `best.pt` on DET val and then reporting DET val would bias the result. Images are
split by filename prefix, so footage from one source stays on one side. *Cost:* the model
trains on about 8 % fewer images, and `best.pt` is picked from a subset of the dev images.

**No early stopping.** The cosine schedule is laid out over the full run, and its last
epochs, at low learning rate, are usually where it settles. To compare training lengths,
run each length as its own schedule.

## Tracker

**Tracking-by-detection with motion first.**
Objects are tiny, so appearance carries little information, while motion and overlap are
cheap and need no extra training.

**Two-stage association (ByteTrack idea).**
Occluded or blurred objects score low. Using those boxes only to extend existing tracks
recovers them without starting tracks from noise.

**Camera motion compensation (as in BoT-SORT).**
A drone's own movement shifts every box at once, which breaks a constant-velocity model.
Corners outside detections are tracked with Lucas-Kanade and a similarity transform is fit
with RANSAC. *Cost:* extra CPU time; a similarity transform cannot model parallax from
tall structures or strong perspective change.

**Size-relative Kalman noise, state `[cx, cy, w, h]`.**
Uncertainty in pixels should differ between a pedestrian and a bus.

**Vehicle classes can match each other.**
A distant vehicle may flip between car, van and truck from frame to frame. Strict
per-class matching would break the track each time. The reported label is a score-weighted
vote. *Cost:* two genuinely different vehicles can be confused, and a label change moves
the track to another class in per-class evaluation. Compare `gmc` with `full`.

**Buffered IoU (optional).**
Two small boxes a few pixels apart have zero IoU. Enlarging both restores a usable
similarity. *Cost:* more wrong matches in crowds. Whether it helps is an experiment.

**ReID (optional).**
Embeddings may only lower the cost of pairs that already overlap and look similar, so a
weak appearance model cannot link distant objects.

**Reported box is the detection, not the filtered state.**
It keeps the detector's localisation, which matters at high HOTA thresholds on tiny boxes.

## Evaluation

**TrackEval for HOTA, CLEAR and identity metrics** rather than a re-implementation. The
project only prepares its inputs (class split, ignored regions, contiguous ids).

**HOTA alongside MOTA.** MOTA is dominated by detection errors and counts an identity
switch once. HOTA splits into detection (DetA) and association (AssA) accuracy, which
says which stage to improve.

**Caching detections, camera motion and embeddings** makes tracker experiments take
CPU time only, and guarantees that presets are compared on identical inputs.
