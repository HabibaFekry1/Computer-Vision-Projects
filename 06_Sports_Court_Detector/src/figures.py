"""Comparison figures.   Usage:  python src/figures.py   (after experiments.py)"""
from dataclasses import replace
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from court import project
from detector import Settings, detect, overlay, tactical, top_view
from experiments import ROOT, TRUTH, errors

OUT, BEST = ROOT / "screenshots", Settings()


def load(name):
    r = TRUTH[TRUTH.image == name].iloc[0]
    return cv2.imread(str(ROOT / "dataset" / "photos" / name)), np.array(json.loads(r.homography_metres_to_pixels))


def show(ax, img, title=""):
    s = 760 / img.shape[1]
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ax.imshow(img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cmap="gray")
    ax.set_title(title, fontsize=9), ax.axis("off")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    ev = pd.read_csv(ROOT / "evaluation.csv")
    ev = ev[ev.method.str.startswith("C")].set_index("image")
    name = next(n for n in ev.index if "players" in n and ev.success[n] and "full" in n)
    img, G = load(name)
    r = detect(img)
    lines = r["img"].copy()
    for fam, c in ((r["along"], (0, 200, 255)), (r["across"], (255, 120, 30))):
        for a, b, d, _ in fam:
            p = np.array([a, b]) * d
            t = np.array([-b, a]) * 3000
            cv2.line(lines, tuple(int(v) for v in p - t), tuple(int(v) for v in p + t), c, 2, cv2.LINE_AA)
    feet = project(G, [(6, 4), (10, 9), (14, 6), (19, 11), (23, 5)])           # example clicks
    clicks = r["img"].copy()
    for i, p in enumerate(feet):
        cv2.circle(clicks, tuple(int(v) for v in p), 11, (40, 40, 220), -1, cv2.LINE_AA)
        cv2.putText(clicks, str(i + 1), (int(p[0]) - 6, int(p[1]) + 6), 0, .5, (255, 255, 255), 2, cv2.LINE_AA)
    fig, ax = plt.subplots(2, 3, figsize=(16, 6.6))
    for a, (t, i) in zip(ax.ravel(), [("1 Photo with clicked positions", clicks), ("2 White-line mask", r["mask"]), ("3 Lines along and across the court", lines),
                                      ("4 Court template fitted (red)", overlay(r)), ("5 Photo from above", top_view(r["img"], r["H"])), ("6 Tactical view", tactical(r["H"], feet)[0])]):
        show(a, i, t)
    save(fig, "pipeline_stages.jpg")

    picks = [next(n for n in ev.index if c in n and ev.success[n]) for c in ("clean", "worn", "uneven")] + [n for n in ev.index if not ev.success[n]][:1]
    fig, ax = plt.subplots(2, len(picks), figsize=(4.6 * len(picks), 5.4), squeeze=False)
    for j, n in enumerate(picks):
        r = detect(load(n)[0])
        show(ax[0, j], overlay(r), f"{n}\n{'solved' if ev.success[n] else 'FAILED'} | error {f"{ev.error_m[n]:.2f}" if ev.error_m[n] < 10 else "over 10"} m | confidence {r['confidence']:.2f}")
        show(ax[1, j], top_view(r["img"], r["H"]))
    save(fig, "results_test_photos.jpg")

    img, G = load(TRUTH[(TRUTH.split == "tune") & (TRUTH.condition == "worn")].image.iloc[0])
    for file, key, values, title in (("E1_white_threshold.jpg", "white", (5, 8, 14, 22, 35), "E1: brightness difference of a white line"),
                                     ("E2_tophat.jpg", "tophat", (5, 9, 13, 21, 35), "E2: top-hat size")):
        fig, ax = plt.subplots(2, 5, figsize=(20, 6.4))
        for j, v in enumerate(values):
            r = detect(img, replace(BEST, **{key: v}))
            e = errors(r["H"], G, r["img"].shape)[1] if r["H"] is not None else np.nan
            show(ax[0, j], r["mask"], f"{key} = {v}"), show(ax[1, j], overlay(r), f"error {e:.2f} m" if e < 100 else "failed")
        fig.suptitle(title, fontsize=11)
        save(fig, file)


if __name__ == "__main__":
    main()
