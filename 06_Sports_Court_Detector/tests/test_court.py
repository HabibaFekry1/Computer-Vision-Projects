import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from court import project                              # noqa: E402
from detector import detect, homographies             # noqa: E402
from experiments import ROOT, TRUTH, errors           # noqa: E402


def test_batch_homography_matches_opencv():
    a = np.float64([[[0, 0], [28, 0], [28, 15], [0, 15]]])
    b = np.float64([[[200, 150], [900, 170], [1200, 600], [50, 580]]])
    assert np.allclose(homographies(a, b)[0], cv2.getPerspectiveTransform(np.float32(a[0]), np.float32(b[0])), rtol=1e-3, atol=1e-4)


def test_half_court_photo():
    r = TRUTH[(TRUTH.view == "half") & (TRUTH.condition == "clean")].iloc[0]
    d = detect(cv2.imread(str(ROOT / "dataset" / "photos" / r.image)))
    G = np.array(json.loads(r.homography_metres_to_pixels))
    assert errors(d["H"], G, d["img"].shape)[1] < .1
    p = project(np.linalg.inv(d["H"]), project(G, [(4, 10)]))[0]
    assert np.hypot(p[0] - 4, p[1] - 10) < .15


def test_empty_photo():
    assert detect(np.full((720, 1280, 3), 90, np.uint8))["H"] is None
