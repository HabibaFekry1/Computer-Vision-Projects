"""Run with:  python -m pytest tests"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from metrics import cer, corner_error, iou                              # noqa: E402
from scanner import Config, detect, homography, order_corners, scan     # noqa: E402

QUAD = np.float32([[180, 120], [640, 160], [600, 860], [140, 800]])


def synthetic_page():
    img = np.full((1000, 800, 3), (60, 90, 120), np.uint8)
    cv2.fillConvexPoly(img, QUAD.astype(int), (235, 235, 235))
    return img


def test_homography_matches_opencv():
    dst = np.float32([[0, 0], [500, 0], [500, 700], [0, 700]])
    assert np.allclose(homography(QUAD, dst), cv2.getPerspectiveTransform(QUAD, dst), atol=1e-3)


def test_corner_order_does_not_depend_on_input_order():
    for shift in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        assert np.allclose(order_corners(QUAD[shift]), QUAD)


def test_both_detectors_find_a_clear_page():
    img = synthetic_page()
    for method in ("contour", "hough", "auto"):
        d = detect(img, Config(method=method))
        assert corner_error(d.corners, QUAD, img.shape) < 1, method
        assert d.confidence > 0.6 and not d.warnings, method


def test_blank_photo_is_never_reported_as_reliable():
    d, _, _ = scan(np.full((800, 600, 3), 128, np.uint8))
    assert d.corners is None or d.warnings


def test_metrics():
    assert abs(iou(QUAD, QUAD) - 1) < 1e-4 and iou(None, QUAD) == 0
    assert cer("kitten", "sitting") == 3 / 7
