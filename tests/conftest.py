"""Synthetic VisDrone-format data, so tests need no downloads."""
import numpy as np
import pytest
from PIL import Image

# (track id, start x, start y, width, height, velocity x, category)
OBJECTS = [(1, 40, 60, 40, 24, 6, 4), (2, 300, 150, 14, 30, -3, 1), (3, 60, 230, 70, 36, 4, 9)]


def mot_rows(num_frames=12):
    rows = []
    for frame in range(1, num_frames + 1):
        for track_id, x, y, w, h, vx, category in OBJECTS:
            rows.append([frame, track_id, x + vx * (frame - 1), y, w, h, 1, category, 0, 0])
    return np.array(rows, dtype=float)


@pytest.fixture
def mot_root(tmp_path):
    rng = np.random.default_rng(0)
    background = Image.fromarray(rng.integers(0, 255, (90, 120, 3), dtype=np.uint8)).resize((480, 360))
    rows = mot_rows()
    folder = tmp_path / "mot" / "sequences" / "synthetic"
    folder.mkdir(parents=True)
    (tmp_path / "mot" / "annotations").mkdir()
    for frame in range(1, 13):
        background.save(folder / f"{frame:07d}.jpg")
    np.savetxt(tmp_path / "mot" / "annotations" / "synthetic.txt", rows, fmt="%d", delimiter=",")
    return tmp_path / "mot"


@pytest.fixture
def det_root(tmp_path):
    root = tmp_path / "det"
    (root / "images").mkdir(parents=True)
    (root / "annotations").mkdir()
    for i in range(2):
        Image.new("RGB", (800, 600), (90, 90, 90)).save(root / "images" / f"{i}.jpg")
        (root / "annotations" / f"{i}.txt").write_text(
            "10,10,50,40,1,4,0,0\n"
            "200,100,12,28,1,1,0,2,\n"      # trailing comma, as in the real files
            "400,300,100,100,0,0,0,0\n"     # ignored region
            "600,400,30,30,0,11,0,0\n")     # 'others' is never scored
    return root
