import cv2
import numpy as np
import pytest

from vdtrack.tracking.gmc import CameraMotionEstimator
from vdtrack.tracking.kalman import KalmanBox
from vdtrack.tracking.matching import assign
from vdtrack.tracking.postprocess import interpolate_gaps
from vdtrack.tracking.presets import resolve_preset
from vdtrack.tracking.tracker import Tracker, TrackerConfig
from vdtrack.utils import load_config

PRESETS = load_config("configs/tracker.yaml")
# The tests use small synthetic scores, so pin the thresholds they were written for.
PRESETS["base"].update(high_threshold=0.5, low_threshold=0.1, new_track_threshold=0.6)


def car(x, score=0.9, label=4):
    return [x, 50, x + 40, 80, score, label]


def run(config, frames):
    tracker = Tracker(config)
    return [tracker.update(np.array(f, dtype=float).reshape(-1, 6)) for f in frames]


def test_assignment_respects_threshold():
    matches, rows, cols = assign(np.array([[0.1, 0.9], [0.9, 0.95]]), max_cost=0.5)
    assert matches == [(0, 0)] and rows == [1] and cols == [1]


def test_stable_ids_for_moving_objects():
    frames = [[car(10 + 5 * t), car(400 - 5 * t)] for t in range(10)]
    outputs = run(TrackerConfig(camera_motion=False), frames)
    assert all(sorted(o[:, 0].tolist()) == [1, 2] for o in outputs)


@pytest.mark.parametrize("use_low, expected", [(True, 6), (False, 5)])
def test_low_score_stage_keeps_an_occluded_object(use_low, expected):
    frames = [[car(10 + 4 * t, 0.2 if t == 3 else 0.9)] for t in range(6)]
    outputs = run(TrackerConfig(use_low_score=use_low, camera_motion=False), frames)
    assert sum(len(o) for o in outputs) == expected


@pytest.mark.parametrize("max_age, same_id", [(30, True), (1, False)])
def test_track_memory_across_a_gap(max_age, same_id):
    frames = [[car(10 + 4 * t)] if t not in (5, 6, 7) else [] for t in range(12)]
    outputs = run(TrackerConfig(max_age=max_age, camera_motion=False), frames)
    assert bool(outputs[-1][0, 0] == 1) == same_id


def test_unconfirmed_track_is_not_reported():
    outputs = run(TrackerConfig(camera_motion=False), [[car(10)], [car(10), car(300)], [car(10)]])
    assert [len(o) for o in outputs] == [1, 1, 1]


def test_class_groups_allow_vehicle_flicker():
    frames = [[car(10, label=4)], [car(12, label=4)], [car(14, label=5)], [car(16, label=4)]]
    grouped = run(resolve_preset(PRESETS, "full"), frames)
    assert [o[0, 0] for o in grouped] == [1, 1, 1, 1]
    assert grouped[2][0, 6] == 4  # voted label
    strict = run(resolve_preset(PRESETS, "gmc"), frames)
    assert len(strict[2]) == 0


def test_preset_inheritance_changes_one_thing_at_a_time():
    sort, memory = resolve_preset(PRESETS, "sort"), resolve_preset(PRESETS, "memory")
    changed = {k for k in vars(sort) if getattr(sort, k) != getattr(memory, k)}
    assert changed == {"max_age"}


def test_camera_motion_recovers_a_known_shift():
    rng = np.random.default_rng(1)
    canvas = cv2.GaussianBlur(rng.integers(0, 255, (500, 700), dtype=np.uint8), (5, 5), 0)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    estimator = CameraMotionEstimator()
    estimator(canvas[50:450, 50:650])
    affine = estimator(canvas[40:440, 30:630])  # content moves by (+20, +10)
    np.testing.assert_allclose(affine[:, 2], [20, 10], atol=0.5)
    np.testing.assert_allclose(affine[:, :2], np.eye(2), atol=0.01)


def test_kalman_camera_compensation_moves_the_box():
    box = KalmanBox(np.array([10, 10, 30, 50]))
    box.apply_camera_motion(np.array([[1, 0, 100], [0, 1, -5]], dtype=float))
    np.testing.assert_allclose(box.box, [110, 5, 130, 45])


def test_interpolation_fills_short_gaps_only():
    rows = np.array([[1, 1, 0, 0, 10, 10, 1, 4], [4, 1, 30, 0, 10, 10, 1, 4],
                     [20, 1, 90, 0, 10, 10, 1, 4]], dtype=float)
    filled = interpolate_gaps(rows, max_gap=5)
    assert filled[:, 0].tolist() == [1, 2, 3, 4, 20]
    assert filled[1, 2] == pytest.approx(10)
