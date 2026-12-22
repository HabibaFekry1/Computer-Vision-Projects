import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from stitcher import Settings, blend, stitch, to_cylinder   # noqa: E402


@pytest.mark.parametrize("name", ["notebook", "notes", "tricks"])
def test_order_and_alignment(name):
    folder = ROOT / "dataset" / "simulated" / name
    truth = json.loads((folder / "truth.json").read_text())
    r = stitch([cv2.imread(str(f)) for f in sorted(folder.glob("*.jpg"))])
    assert [i + 1 for i in r["order"]] == truth["left_to_right"]
    H = [np.array(h) for h in truth["source_to_view"]]
    a, b = r["order"][1], r["order"][2]
    p = np.float32([[[450, 260], [600, 400]]])
    want = cv2.perspectiveTransform(p, H[b] @ np.linalg.inv(H[a]))
    got = cv2.perspectiveTransform(p, np.linalg.inv(r["T"][b]) @ r["T"][a])
    assert np.abs(want - got).max() < 2


def test_unrelated_photos_are_refused():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        stitch([cv2.GaussianBlur(rng.integers(0, 255, (300, 400, 3), np.uint8), (0, 0), 3) for _ in range(3)])


def test_blending_keeps_a_constant_image():
    img, a, b = np.full((128, 256, 3), 120, np.uint8), np.zeros((128, 256), np.uint8), np.zeros((128, 256), np.uint8)
    a[:, :160], b[:, 100:] = 255, 255
    for mode in ("none", "feather", "multiband"):
        out, _ = blend([img, img], [a, b], Settings(blend=mode))
        assert np.abs(out.astype(int) - 120).max() <= 2


def test_cylinder_centre_does_not_move():
    assert np.allclose(to_cylinder(np.float32([[200, 150]]), 500, (300, 400)), [[200, 150]])
