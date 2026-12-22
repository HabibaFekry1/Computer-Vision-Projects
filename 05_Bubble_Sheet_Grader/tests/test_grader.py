import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from experiments import ROOT, TRUTH                      # noqa: E402
from grade import item_analysis                          # noqa: E402
from grader import Settings, decide, read_sheet          # noqa: E402


def test_decisions():
    s = Settings()
    assert decide([0, 1, 0, 0], s, "ABCD") == ("B", "")
    assert decide([0, 1, 1, 0], s, "ABCD")[0] == "*"
    assert decide([0, 0, 0, 0], s, "ABCD") == ("-", "blank")
    assert decide([0, .5, 0, 0], s, "ABCD")[1] == "unclear mark"


def test_upside_down_sheet_is_read():
    r = TRUTH.iloc[0]
    x = read_sheet(cv2.rotate(cv2.imread(str(ROOT / "dataset" / "photos" / r.image)), cv2.ROTATE_180))
    assert x["student"] == r.student and x["answers"] == r.answers


def test_photo_without_markers():
    assert read_sheet(np.full((800, 600, 3), 200, np.uint8)) is None


def test_facility():
    items = item_analysis([dict(answers="A" * 40), dict(answers="B" * 40)], "A" * 40)
    assert (items.facility == .5).all()
