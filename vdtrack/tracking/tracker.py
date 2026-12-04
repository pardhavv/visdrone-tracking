"""Online multi-object tracker: SORT and ByteTrack behaviour from one implementation."""
from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np
from torchvision.ops import nms
import torch

from vdtrack.constants import MOT_EVAL_CLASSES
from vdtrack.tracking.gmc import IDENTITY
from vdtrack.tracking.kalman import KalmanBox
from vdtrack.tracking.matching import FORBIDDEN, assign, cosine_distance, fuse_appearance, similarity


@dataclass
class TrackerConfig:
    classes: tuple[int, ...] = MOT_EVAL_CLASSES
    high_threshold: float = 0.5     # detections used in the first association
    low_threshold: float = 0.1      # floor for the second association
    new_track_threshold: float = 0.6
    use_low_score: bool = True      # ByteTrack second stage
    match_iou: float = 0.2          # minimum similarity, first stage
    low_match_iou: float = 0.5      # minimum similarity, second stage
    confirm_iou: float = 0.3        # minimum similarity for unconfirmed tracks
    fuse_score: bool = True         # weight similarity by detection confidence
    max_age: int = 30               # frames a lost track is kept
    box_buffer: float = 0.0         # buffered IoU expansion ratio
    camera_motion: bool = True
    class_groups: list = field(default_factory=list)  # classes allowed to match each other
    group_nms_iou: float = 0.8      # remove cross-class duplicates within a group
    appearance: bool = False
    appearance_threshold: float = 0.25
    appearance_proximity: float = 0.1
    appearance_momentum: float = 0.9
    min_track_length: int = 1       # offline filter applied to the finished sequence
    interpolate_gap: int = 0        # offline linear interpolation of gaps up to this length

    @classmethod
    def from_dict(cls, data: dict) -> "TrackerConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise KeyError(f"Unknown tracker settings: {sorted(unknown)}")
        values = dict(data)
        if "classes" in values:
            values["classes"] = tuple(values["classes"])
        return cls(**values)


class Track:
    def __init__(self, track_id: int, detection: np.ndarray, group: int, feature, frame: int):
        self.id = track_id
        self.group = group
        self.filter = KalmanBox(detection[:4])
        self.votes: dict[int, float] = {}
        self.feature = None
        self.confirmed = False
        self.last_frame = frame
        self._absorb(detection, feature, momentum=0.0)

    def _absorb(self, detection: np.ndarray, feature, momentum: float) -> None:
        self.detection = detection.copy()
        label = int(detection[5])
        self.votes[label] = self.votes.get(label, 0.0) + float(detection[4])
        if feature is not None:
            mixed = feature if self.feature is None else momentum * self.feature + (1 - momentum) * feature
            self.feature = mixed / max(np.linalg.norm(mixed), 1e-12)

    def update(self, detection: np.ndarray, feature, frame: int, momentum: float) -> None:
        self.filter.update(detection[:4])
        self._absorb(detection, feature, momentum)
        self.last_frame = frame
        self.confirmed = True

    @property
    def label(self) -> int:
        """Score-weighted majority class over the track's history."""
        return max(self.votes, key=self.votes.get)


class Tracker:
    def __init__(self, config: TrackerConfig):
        self.config = config
        self.tracks: list[Track] = []
        self.frame = 0
        self.next_id = 1
        groups = config.class_groups or [[c] for c in config.classes]
        self.group_of = {int(c): i for i, members in enumerate(groups) for c in members}
        missing = set(config.classes) - set(self.group_of)
        if missing:
            raise ValueError(f"class_groups does not cover classes {sorted(missing)}")

    def _prepare(self, detections: np.ndarray, features):
        cfg = self.config
        detections = np.asarray(detections, dtype=np.float64).reshape(-1, 6)
        keep = np.isin(detections[:, 5].astype(int), cfg.classes) & (detections[:, 4] >= cfg.low_threshold)
        keep &= (detections[:, 2] > detections[:, 0]) & (detections[:, 3] > detections[:, 1])
        index = np.flatnonzero(keep)
        groups = np.array([self.group_of[int(c)] for c in detections[index, 5]], dtype=int)
        survivors = []
        for group in np.unique(groups):
            members = index[groups == group]
            chosen = nms(torch.from_numpy(detections[members, :4]),
                         torch.from_numpy(detections[members, 4]), cfg.group_nms_iou)
            survivors.extend(members[chosen.numpy()])
        survivors = np.sort(np.asarray(survivors, dtype=int))
        if cfg.appearance:
            if features is None or len(features) != len(detections):
                raise ValueError("appearance=True needs one embedding per detection")
            features = np.asarray(features)[survivors]
        else:
            features = None
        return detections[survivors], features

    def _associate(self, tracks, dets, features, det_index, min_similarity, fuse, use_appearance):
        """Match ``tracks`` to ``dets[det_index]``; returns matches and leftovers."""
        cfg = self.config
        if not tracks or not det_index:
            return [], list(tracks), list(det_index)
        chosen = dets[det_index]
        predicted = np.stack([t.filter.box for t in tracks])
        overlap = similarity(predicted, chosen[:, :4], cfg.box_buffer)
        score = overlap * chosen[None, :, 4] if fuse else overlap
        cost = 1.0 - score
        # The geometric gate uses raw overlap so confidence only affects ranking.
        cost[overlap < min_similarity] = 1.0
        if use_appearance and features is not None:
            appearance = cosine_distance(np.stack([t.feature for t in tracks]), features[det_index])
            cost = fuse_appearance(cost, appearance, overlap,
                                   cfg.appearance_threshold, cfg.appearance_proximity)
        det_groups = np.array([self.group_of[int(c)] for c in chosen[:, 5]])
        track_groups = np.array([t.group for t in tracks])
        cost[track_groups[:, None] != det_groups[None, :]] = FORBIDDEN
        matches, free_tracks, free_dets = assign(cost, max_cost=1.0 - 1e-6)
        return (
            [(tracks[i], det_index[j]) for i, j in matches],
            [tracks[i] for i in free_tracks],
            [det_index[j] for j in free_dets],
        )

    def update(self, detections: np.ndarray, features=None, affine: np.ndarray | None = None) -> np.ndarray:
        """Advance one frame.

        ``detections`` is ``(N, 6)``: x1, y1, x2, y2, score, class.
        Returns ``(M, 7)``: track id, x1, y1, x2, y2, score, class.
        """
        cfg = self.config
        self.frame += 1
        dets, features = self._prepare(detections, features)
        for track in self.tracks:
            track.filter.predict()
            if cfg.camera_motion and affine is not None and not np.array_equal(affine, IDENTITY):
                track.filter.apply_camera_motion(affine)

        high = [i for i in range(len(dets)) if dets[i, 4] >= cfg.high_threshold]
        low = [i for i in range(len(dets)) if dets[i, 4] < cfg.high_threshold]
        confirmed = [t for t in self.tracks if t.confirmed]
        tentative = [t for t in self.tracks if not t.confirmed]

        # Stage 1: confirmed tracks (including recently lost ones) vs confident detections.
        matches, unmatched, high = self._associate(
            confirmed, dets, features, high, cfg.match_iou, cfg.fuse_score, cfg.appearance)

        # Stage 2: tracks seen last frame get a chance with low-confidence detections.
        if cfg.use_low_score:
            recent = [t for t in unmatched if t.last_frame == self.frame - 1]
            second, _, _ = self._associate(recent, dets, features, low, cfg.low_match_iou, False, False)
            matches += second

        # Unconfirmed tracks must be re-detected immediately or they are discarded.
        third, rejected, high = self._associate(
            tentative, dets, features, high, cfg.confirm_iou, cfg.fuse_score, cfg.appearance)
        matches += third

        for track, j in matches:
            track.update(dets[j], None if features is None else features[j],
                         self.frame, cfg.appearance_momentum)

        discard = {id(t) for t in rejected}
        self.tracks = [t for t in self.tracks
                       if id(t) not in discard and self.frame - t.last_frame <= cfg.max_age]

        for j in high:
            if dets[j, 4] >= cfg.new_track_threshold:
                track = Track(self.next_id, dets[j], self.group_of[int(dets[j, 5])],
                              None if features is None else features[j], self.frame)
                track.confirmed = self.frame == 1
                self.next_id += 1
                self.tracks.append(track)

        output = [[t.id, *t.detection[:5], t.label] for t in self.tracks
                  if t.confirmed and t.last_frame == self.frame]
        return np.asarray(output, dtype=np.float64).reshape(-1, 7)
