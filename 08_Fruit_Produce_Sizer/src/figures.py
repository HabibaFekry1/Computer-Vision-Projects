"""Comparison figures.   Usage:  python src/figures.py   (after experiments.py)"""
from dataclasses import replace

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from calibrate import ROOT, find_boards, load_camera
from experiments import TRUTH
from sizer import Settings, draw, measure

OUT, BEST = ROOT / "screenshots", Settings()
K, DIST = load_camera()


def show(ax, img, title=""):
    s = 700 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ax.imshow(img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cmap="gray")
    ax.set_title(title, fontsize=9), ax.axis("off")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def photo(split, cond):
    n = TRUTH[(TRUTH.split == split) & (TRUTH.condition == cond)].image.iloc[0]
    return cv2.imread(str(ROOT / "dataset" / "photos" / n)), n


def main():
    OUT.mkdir(exist_ok=True)
    img, n = photo("test", "tilted")
    items, d = measure(img, K, DIST)
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.7))
    show(ax[0], img, "1 Photo"), show(ax[1], cv2.polylines(d["img"].copy(), [np.int32(d["card"])], True, (255, 140, 0), 5),
                                     f"2 Undistorted, card found, camera height {d['height']:.0f} mm")
    show(ax[2], d["mask"] * 255, "3 Segmentation"), show(ax[3], draw(d, items), "4 Length x width")
    save(fig, "pipeline_stages.jpg")

    fig, ax = plt.subplots(1, 4, figsize=(18, 3.7))
    for a, c in zip(ax, ("overhead", "tilted", "uneven", "colored_table")):
        img, n = photo("test", c)
        items, d = measure(img, K, DIST)
        show(a, draw(d, items), c)
    save(fig, "results_test_photos.jpg")

    img, n = photo("tune", "uneven")
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.7))
    show(ax[0], img, f"Input ({n})")
    for a, v in zip(ax[1:], ("gray_otsu", "color_otsu", "grabcut")):
        show(a, measure(img, K, DIST, replace(BEST, segment=v))[1]["mask"] * 255, v)
    save(fig, "E1_segmentation.jpg")
    fig, ax = plt.subplots(1, 5, figsize=(20, 3.4))
    for a, v in zip(ax, (0, .1, .3, .6, 1.0)):
        show(a, measure(img, K, DIST, replace(BEST, light_weight=v))[1]["mask"] * 255, f"brightness weight {v}")
    save(fig, "E2_brightness_weight.jpg")

    e = pd.read_csv(ROOT / "evaluation.csv", keep_default_na=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for a, m, t in ((ax[0], "B flat plane", "Flat plane"), (ax[1], "D 3D ellipsoid fit", "3D ellipsoid fit")):
        r = e[e.method == m]
        for c, col, l in (("length", "#257de0", "length"), ("width", "#f47230", "width")):
            a.scatter(r[f"{c}_mm"].astype(float), r[f"measured_{c}"].astype(float) - r[f"{c}_mm"].astype(float), s=34, color=col, ec="white", label=l)
        a.axhline(0, color="#191919", lw=1), a.set_title(t, loc="left"), a.set_xlabel("True size, mm")
        a.grid(axis="y", color="#eee"), a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Measured minus true, mm"), ax[0].legend(frameon=False)
    save(fig, "E5_size_error.png")

    fig, ax = plt.subplots(1, 4, figsize=(18, 3.7))
    for j, (folder, name) in enumerate((("calibration", "simulated board"), ("calibration_real", "real board (OpenCV sample)"))):
        boards, _ = find_boards(ROOT / "dataset" / folder, 9, 6)
        for k, f in enumerate(list(boards)[1:3]):
            im = cv2.imread(str(ROOT / "dataset" / folder / f))
            cv2.drawChessboardCorners(im, (9, 6), boards[f], True)
            show(ax[2 * j + k], im, name)
    save(fig, "calibration.jpg")


if __name__ == "__main__":
    main()
