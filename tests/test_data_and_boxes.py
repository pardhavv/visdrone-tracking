from pathlib import Path

import numpy as np

from vdtrack.boxes import covered_fraction, iou_matrix
from vdtrack.data.dataset import TiledDetectionDataset, crop_boxes
from vdtrack.data.visdrone import DetSample, load_det_split, load_mot_split, split_train_dev
from vdtrack.detection.inference import tile_origins


def test_iou_hand_computed():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b), [[1 / 3, 0.0]])


def test_covered_fraction_counts_overlapping_regions_once():
    box = np.array([[0, 0, 10, 10]])
    regions = np.array([[0, 0, 6, 10], [4, 0, 8, 10]])
    np.testing.assert_allclose(covered_fraction(box, regions), [0.8])


def test_det_parser_separates_objects_and_ignored(det_root):
    sample = load_det_split(det_root)[0]
    assert sample.labels.tolist() == [4, 1]
    assert sample.occlusion.tolist() == [0, 2]
    assert len(sample.ignore_boxes) == 1
    assert sample.boxes[0].tolist() == [10, 10, 60, 50]


def test_mot_loader(mot_root):
    sequence = load_mot_split(mot_root)[0]
    assert len(sequence) == 12
    assert sequence.ground_truth().shape == (36, 10)


def test_crop_drops_mostly_invisible_boxes():
    boxes = np.array([[0, 0, 10, 10], [95, 0, 115, 10]], dtype=float)
    cropped, keep = crop_boxes(boxes, (0, 0, 100, 100), min_visibility=0.4)
    assert keep.tolist() == [True, False]
    assert cropped.tolist() == [[0, 0, 10, 10]]


def test_dataset_boxes_stay_inside_tile(det_root):
    dataset = TiledDetectionDataset(load_det_split(det_root), tile_size=320, tiles_per_image=5)
    for i in range(len(dataset)):
        image, target = dataset[i]
        boxes = target["boxes"]
        assert max(image.shape[1:]) <= 320
        if len(boxes):
            assert boxes.min() >= 0
            assert boxes[:, 2].max() <= image.shape[2] + 1e-3
            assert boxes[:, 3].max() <= image.shape[1] + 1e-3


def test_tiles_cover_the_image_with_overlap():
    for length in (640, 641, 1360, 2000):
        origins = tile_origins(length, 640, 0.2)
        assert origins[0] == 0 and origins[-1] + 640 >= length
        assert all(b - a <= 512 for a, b in zip(origins, origins[1:]))


def test_dev_split_keeps_source_groups_together():
    empty = np.zeros((0, 4))
    samples = [DetSample(Path(f"{g:07d}_{i:05d}.jpg"), empty, empty[:, 0], empty[:, 0], empty[:, 0], empty)
               for g in range(30) for i in range(1 + g % 5)]
    train, dev = split_train_dev(samples, 0.1)
    prefixes = lambda part: {s.image_path.stem.split("_")[0] for s in part}
    assert not prefixes(train) & prefixes(dev)
    assert len(train) + len(dev) == len(samples)
    assert 0.05 * len(samples) <= len(dev) <= 0.15 * len(samples)
    assert [s.image_path for s in split_train_dev(samples, 0.1)[1]] == [s.image_path for s in dev]
