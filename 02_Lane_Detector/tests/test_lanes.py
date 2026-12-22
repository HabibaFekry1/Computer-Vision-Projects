import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from lanes import LaneTracker, one_line, split_sides, Settings   # noqa: E402


def road(shift=0):
    img = np.full((540, 960, 3), 80, np.uint8)
    cv2.line(img, (200 + shift, 510), (440 + shift, 330), (255, 255, 255), 9)
    cv2.line(img, (800 + shift, 510), (540 + shift, 330), (60, 200, 230), 9)
    return img


def test_both_lines_and_offset():
    t = LaneTracker()
    r = t.update(road())
    assert abs(np.polyval(r["left"], 510) - 200) < 8 and abs(np.polyval(r["right"], 510) - 800) < 8
    assert LaneTracker().update(road(-60))["offset"] > r["offset"]      # lane moves left = car is further right


def test_line_is_remembered_for_a_while():
    t = LaneTracker()
    t.update(road())
    empty = np.full((540, 960, 3), 80, np.uint8)
    assert t.update(empty)["left"] is not None
    for _ in range(t.s.hold):
        r = t.update(empty)
    assert r["left"] is None


def test_flat_lines_are_ignored():
    assert split_sides([[100, 400, 400, 410]], Settings()) == ([], []) and one_line([]) is None
