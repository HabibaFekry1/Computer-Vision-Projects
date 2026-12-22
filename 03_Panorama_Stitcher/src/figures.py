"""Comparison figures and final panoramas.   Usage:  python src/figures.py"""
from dataclasses import replace

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from get_data import DATA, ROOT
from stitcher import Settings, find_features, match, stitch

OUT, RES, BEST = ROOT / "screenshots", ROOT / "results", Settings()


def load(folder):
    return [cv2.imread(str(f)) for f in sorted((DATA / folder).glob("*.jpg"))]


def show(ax, img, title=""):
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), interpolation="antialiased")
    ax.set_title(title, fontsize=9), ax.axis("off")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def matches_image(a, b, s, step):
    """Side-by-side view: green = agrees with the homography, red = rejected by RANSAC."""
    fa, fb = find_features(a, s), find_features(b, s)
    m = match(fa, fb, s)
    p, q = fa[0][m[:, 0]], fb[0][m[:, 1]]
    H, inl = cv2.findHomography(p, q, cv2.RANSAC, s.ransac)
    out = np.hstack([a, b])
    for bad in (True, False):
        for x, y, ok in list(zip(p, q, inl.ravel()))[::step]:
            if bool(ok) != bad:
                cv2.line(out, tuple(int(v) for v in x), (int(y[0]) + a.shape[1], int(y[1])), (60, 200, 60) if ok else (50, 50, 235), 1 if ok else 2, cv2.LINE_AA)
    return out, len(m), int(inl.sum())


def main():
    OUT.mkdir(exist_ok=True), RES.mkdir(exist_ok=True)
    photos = load("opencv/boat")
    r = stitch(photos, BEST)
    cv2.imwrite(str(RES / "boat_panorama.jpg"), r["cropped"], [1, 88])
    small = [cv2.resize(p, (600, 400), interpolation=cv2.INTER_AREA) for p in photos]
    fig = plt.figure(figsize=(16, 11))
    grid = fig.add_gridspec(4, 6, height_ratios=[1, 2, 2, 2])
    for i, p in enumerate(small):
        show(fig.add_subplot(grid[0, i]), p, f"photo {i + 1}")
    m, n, k = matches_image(r["images"][1] if r["projection"] == "plane" else photos[1], photos[2], BEST, 4)
    show(fig.add_subplot(grid[1, :3]), m, f"matches after the ratio test: {n}, RANSAC inliers: {k} (green)")
    tint = np.zeros_like(r["layers"][0], np.float32)
    colors = [(255, 140, 60), (60, 200, 255), (110, 220, 90), (200, 110, 240), (80, 120, 255), (230, 220, 80)]
    n_ = np.zeros(tint.shape[:2], np.float32)
    for c, l, col in zip(r["covers"], r["layers"], colors):
        tint[c > 0] += .6 * l[c > 0] + .4 * np.float32(col)
        n_ += c > 0
    show(fig.add_subplot(grid[1, 3:]), (tint / np.maximum(n_, 1)[..., None]).astype(np.uint8), f"warped photos ({r['projection']}, focal length {r['focal']:.0f} px)")
    show(fig.add_subplot(grid[2, :]), r["panorama"], "blended panorama")
    show(fig.add_subplot(grid[3, :]), r["cropped"], "cropped result")
    save(fig, "pipeline_stages.jpg")

    fig, ax = plt.subplots(3, 1, figsize=(14, 10.5))
    for a, (b, e) in zip(ax, (("none", False), ("feather", True), ("multiband", True))):
        p = stitch(photos, replace(BEST, blend=b, exposure=e))["panorama"]
        h, w = p.shape[:2]
        show(a, p[int(.06 * h):int(.5 * h), int(.3 * w):int(.95 * w)], f"blending: {b}{'' if e else ', no exposure correction'}")
    save(fig, "E6_blending.jpg")

    sim = load("simulated/notes")
    r = stitch(sim, BEST)
    a, b = r["order"][0], r["order"][1]
    fig, ax = plt.subplots(2, 3, figsize=(17, 8))
    for x, (d, v) in zip(ax.ravel(), (("sift", .5), ("sift", .75), ("sift", .99), ("orb", .5), ("orb", .75), ("orb", .99))):
        im, n, k = matches_image(sim[a], sim[b], replace(BEST, detector=d, ratio=v), 3)
        show(x, im, f"{d.upper()}, ratio {v}: {n} matches, {k} inliers ({k / n:.0%})")
    save(fig, "E1_E2_matching.jpg")

    cv2.imwrite(str(RES / "notes_panorama.jpg"), r["cropped"], [1, 90])

    sim = load("simulated/notebook")
    r = stitch(sim, BEST)
    fig, ax = plt.subplots(2, 4, figsize=(17, 7), height_ratios=[1, 1.1])
    for i, p in enumerate(sim):
        show(ax[0, i], p, f"view {i + 1} (shuffled)")
    for x in ax[1]:
        x.remove()
    big = fig.add_subplot(2, 1, 2)
    show(big, r["cropped"], "automatic order: " + " - ".join(str(i + 1) for i in r["order"]))
    save(fig, "order_detection.jpg")

    p = stitch(load("opencv/budapest"), BEST)
    cv2.imwrite(str(OUT / "result_map.jpg"), cv2.resize(p["cropped"], None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA), [1, 85])

    s = pd.read_csv(ROOT / "experiments" / "alignment_summary.csv")
    fig, a = plt.subplots(figsize=(7, 3.6))
    for d, c in (("sift", "#257de0"), ("orb", "#f47230")):
        x = s[s.experiment == f"E4 overlap, {d}"]
        a.plot(x.value.astype(float) * 100, x.success * 100, "-o", color=c, lw=2, ms=8, mec="white", label=d.upper())
    a.set(xlabel="Overlap between neighbouring photos, %", ylabel="Series aligned, %", ylim=(0, 105)), a.legend(frameon=False)
    a.spines[["top", "right"]].set_visible(False), a.grid(axis="y", color="#eee")
    save(fig, "E4_overlap.png")


if __name__ == "__main__":
    main()
