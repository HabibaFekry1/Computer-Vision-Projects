"""Comparison figures.   Usage:  python src/figures.py   (after experiments.py)"""
from dataclasses import replace

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from coins import DIAMETER, Settings, count_coins, draw, find_card
from experiments import EXP, ROOT, TRUTH

OUT, BEST = ROOT / "screenshots", Settings()


def show(ax, img, title=""):
    s = 700 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ax.imshow(img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cmap="gray")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def photo(cond, split="test"):
    n = TRUTH[(TRUTH.condition == cond) & (TRUTH.split == split)].image.iloc[0]
    return n, cv2.imread(str(ROOT / "dataset" / "photos" / n)), TRUTH[TRUTH.image == n]


def main():
    OUT.mkdir(exist_ok=True)
    n, img, t = photo("tilted")
    coins, total, d = count_coins(img)
    blur = cv2.GaussianBlur(d["gray"], (BEST.blur,) * 2, 0)
    marked = cv2.polylines(img.copy(), [np.int32(find_card(img))], True, (0, 200, 0), 6)
    fig, ax = plt.subplots(1, 5, figsize=(18, 3.6))
    for a, (name, i) in zip(ax, [("1 Photo", img), ("2 Reference card", marked), ("3 Overhead view, gray + blur", blur),
                                 ("4 Canny edges used by Hough", cv2.Canny(blur, BEST.param1 // 2, BEST.param1)),
                                 (f"5 Result: {len(coins)} coins, {total:.2f} EGP", draw(d["view"], coins))]):
        show(a, i, name)
    save(fig, "pipeline_stages.jpg")

    fig, ax = plt.subplots(2, 6, figsize=(21, 6.4))
    for j, c in enumerate(("plain", "crowded", "tilted", "uneven", "textured", "warm")):
        n, img, t = photo(c)
        coins, total, d = count_coins(img)
        true = sum({"25pt": .25, "50pt": .5, "1EGP": 1}[k] for k in t.coin)
        show(ax[0, j], img, f"{c}: {len(t)} coins, {true:.2f} EGP")
        show(ax[1, j], draw(d["view"], coins), f"found {len(coins)} coins, {total:.2f} EGP")
    save(fig, "results_test_photos.jpg")

    n, img, t = photo("crowded", "tune")
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
    for a, v in zip(ax, (10, 15, 30, 90)):
        coins, total, d = count_coins(img, replace(BEST, param2=v))
        show(a, draw(d["view"], coins), f"param2 = {v}: {len(coins)} circles (true {len(t)})")
    fig.suptitle("E1: votes needed to accept a circle", fontsize=11)
    save(fig, "E1_votes.jpg")

    fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
    for a, v in zip(ax, (3, 7, 15, 31)):
        g = cv2.GaussianBlur(d["gray"], (v, v), 0)
        show(a, cv2.Canny(g, BEST.param1 // 2, BEST.param1), f"kernel {v}: {len(count_coins(img, replace(BEST, blur=v))[0])} of {len(t)} coins")
    fig.suptitle("E2: Gaussian kernel, edge map used by Hough", fontsize=11)
    save(fig, "E2_blur.jpg")

    colors = {"25pt": "#257de0", "50pt": "#f47230", "1EGP": "#00b894"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for a, ref, title in ((ax[0], False, "Diameter straight from HoughCircles"), (ax[1], True, "Diameter after refinement")):
        got = {k: [] for k in DIAMETER}
        for n in TRUTH[TRUTH.split == "test"].image.unique():
            t = TRUTH[TRUTH.image == n]
            for c in count_coins(cv2.imread(str(ROOT / "dataset" / "photos" / n)), replace(BEST, refine=ref))[0]:
                i = np.hypot(t.x - c["x"], t.y - c["y"]).idxmin()
                got[t.coin[i]].append(c["diameter"])
        a.hist(list(got.values()), bins=np.arange(18, 28.1, .25), stacked=True, color=list(colors.values()), label=list(got), edgecolor="white", lw=.5)
        for k, v in DIAMETER.items():
            a.axvline(v, color="#191919", lw=1, ls=":")
        a.set_title(title, loc="left"), a.set_xlabel("Measured diameter, mm  (dotted: true sizes)")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Coins"), ax[0].legend(frameon=False)
    save(fig, "E5_diameters.png")


if __name__ == "__main__":
    main()
