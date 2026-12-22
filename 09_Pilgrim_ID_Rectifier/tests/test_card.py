import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from enhance import flatten_light, white_balance   # noqa: E402
from experiments import ROOT, ROWS, corners_of     # noqa: E402
from enhance import process                        # noqa: E402
from ocr import cer                                # noqa: E402


def test_white_balance_makes_tinted_paper_neutral():
    img = np.full((50, 50, 3), (90, 160, 220), np.uint8)
    out = white_balance(img).reshape(-1, 3).mean(0)
    assert out.max() - out.min() < 2


def test_shadow_disappears_from_blank_paper():
    img = np.full((200, 200, 3), 220, np.uint8)
    img[:, 100:] = 90
    out = flatten_light(img)
    assert abs(int(out[100, 30, 0]) - int(out[100, 170, 0])) < 5


def test_corners_on_an_easy_card():
    r = next(r for r in ROWS if r.image == "card1_even.jpg")
    det, _, _ = process(cv2.imread(str(ROOT / "dataset" / "photos" / r.image)))
    assert np.linalg.norm(det.corners - corners_of(r), axis=1).max() < 10


def test_cer():
    assert cer({"a": "B12"}, {"a": "B12"}) == 0 and cer({"a": "B1"}, {"a": "B12"}) == 1 / 3
