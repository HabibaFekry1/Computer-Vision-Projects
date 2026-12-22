import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from isp import Settings, black_level, demosaic, run, simulate_raw, wb_gains   # noqa: E402


def test_black_level():
    assert np.allclose(black_level(np.array([[64, 1023]], np.uint16)), [[0, 1]])


def test_flat_color_survives_every_demosaicing():
    raw, _ = simulate_raw(np.full((32, 32, 3), (60, 120, 200), np.uint8), noise=0)
    for m in ("nearest", "bilinear", "malvar"):
        out = demosaic(black_level(raw), m)[8:24, 8:24]
        assert out.std(axis=(0, 1)).max() < 1e-3, m


def test_gray_card_gives_the_true_gains():
    raw, ideal = simulate_raw(np.full((64, 64, 3), 150, np.uint8), "lamp", 0)
    for m in ("gray_world", "white_patch", "shades_of_gray"):
        assert np.allclose(wb_gains(demosaic(black_level(raw)), m), ideal, rtol=.02), m


def test_full_pipeline_restores_a_smooth_image():
    g = np.linspace(40, 220, 64).astype(np.uint8)
    img = np.repeat(np.tile(g, (64, 1))[..., None], 3, 2)
    raw, ideal = simulate_raw(img, noise=0)
    out = run(raw, Settings(wb="camera"), ideal)["gamma"] * 255
    assert abs(out[4:-4, 4:-4] - img[4:-4, 4:-4] * .95 ** (1 / 2.2)).mean() < 1.5
