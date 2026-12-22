import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from coins import classify, count_coins          # noqa: E402
from experiments import ROOT, TRUTH              # noqa: E402


def test_size_and_colour_rules():
    assert classify(21.1, (3, 3), True)[0] == "25pt"
    assert classify(23.1, (40, 38), True)[0] == "50pt"
    assert classify(24.8, (40, 4), True)[0] == "1EGP"
    assert classify(23.6, (40, 4), True)[0] == "1EGP"      # colour corrects a size error


def test_photo_without_card_is_reported():
    assert count_coins(np.zeros((600, 800, 3), np.uint8))[0] is None


def test_one_photo():
    n = TRUTH.image.iloc[0]
    coins, _, _ = count_coins(cv2.imread(str(ROOT / "dataset" / "photos" / n)))
    assert len(coins) == (TRUTH.image == n).sum()
