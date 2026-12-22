import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from calibrate import load_camera                 # noqa: E402
from experiments import ROOT, TRUTH               # noqa: E402
from sizer import fit_ellipsoid, measure          # noqa: E402


def test_ellipsoid_fit_recovers_a_sphere():
    """Rays touching a 60 mm sphere seen from 400 mm must give 60 x 60 mm."""
    C, c = np.array([0, 0, -400.]), np.array([50, 20, -30.])
    v = c - C
    D = np.linalg.norm(v)
    u = np.cross(v, [1, 0, 0]) / np.linalg.norm(np.cross(v, [1, 0, 0]))
    w = np.cross(v, u) / D
    s = 30 / D
    rays = np.array([v / D * np.sqrt(1 - s * s) + s * (np.cos(t) * u + np.sin(t) * w) for t in np.linspace(0, 6.28, 90)])
    p, err = fit_ellipsoid(rays, C, [70, 50, 45, 25, .3])
    assert abs(p[0] - 60) < .1 and abs(p[1] - 60) < .1 and err < 1e-3


def test_photo():
    n = TRUTH.image.iloc[0]
    items, _ = measure(cv2.imread(str(ROOT / "dataset" / "photos" / n)), *load_camera())
    assert len(items) == (TRUTH.image == n).sum()
    assert abs(max(i["length"] for i in items) - TRUTH[TRUTH.image == n].length_mm.max()) < 4
