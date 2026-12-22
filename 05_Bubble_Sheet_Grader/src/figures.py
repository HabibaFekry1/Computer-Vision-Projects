"""Comparison figures.   Usage:  python src/figures.py   (after experiments.py and grade.py)"""
from dataclasses import replace

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import KEY, ROOT, TRUTH
from grader import Settings, annotate, read_sheet
from template import answer_bubble

OUT, BEST = ROOT / "screenshots", Settings()


def show(ax, img, title="", size=9):
    s = min(900 / max(img.shape[:2]), 1)
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ax.imshow(img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=size), ax.axis("off")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    n = TRUTH[(TRUTH.light == "shadow")].image.iloc[2]
    photo = cv2.imread(str(ROOT / "dataset" / "photos" / n))
    r = read_sheet(photo)
    m = photo.copy()
    for p in r["markers"]:
        cv2.circle(m, tuple(int(v) for v in p), 45, (0, 200, 0), 10)
    b = r["sheet"].copy()
    for x, y in r["bubbles"]:
        cv2.circle(b, (int(x), int(y)), 17, (0, 160, 0), 2, cv2.LINE_AA)
    fig, ax = plt.subplots(1, 5, figsize=(19, 5.6))
    for a, (t, i) in zip(ax, [("1 Photo with corner markers", m), ("2 Flat sheet", r["sheet"]), ("3 Adaptive threshold", 255 - r["ink"]),
                              (f"4 Bubble contours ({len(r['bubbles'])} of 220)", b), ("5 Graded", annotate(r, KEY))]):
        show(a, i, t, 11)
    save(fig, "pipeline_stages.jpg")

    t = TRUTH[TRUTH.image.str.startswith("tune_03")].iloc[0]
    photo = cv2.imread(str(ROOT / "dataset" / "photos" / t.image))
    fig, ax = plt.subplots(1, 6, figsize=(19, 4.4))
    x0, y0 = answer_bubble(4, 0)
    y0, y1, x0, x1 = y0 - 30, y0 + 300, x0 - 110, x0 + 270
    show(ax[0], read_sheet(photo)["sheet"][y0:y1, x0:x1], "Input (part of the sheet)")
    for a, C in zip(ax[1:], (10, 25, 40, 55, 110)):
        r = read_sheet(photo, replace(BEST, C=C))
        show(a, 255 - r["ink"][y0:y1, x0:x1], f"C = {C} | {sum(p == q for p, q in zip(r['answers'], t.answers))}/40 answers read correctly")
    fig.suptitle(f"E1: constant C of the adaptive threshold ({t.image})", fontsize=11)
    save(fig, "E1_constant_C.jpg")
    fig, ax = plt.subplots(1, 5, figsize=(17, 4.6))
    for a, v in zip(ax, (15, 31, 61, 101, 151)):
        r = read_sheet(photo, replace(BEST, block=v))
        show(a, 255 - r["ink"][y0:y1, x0:x1], f"block = {v} | {sum(p == q for p, q in zip(r['answers'], t.answers))}/40 correct")
    fig.suptitle("E3: block size of the adaptive threshold", fontsize=11)
    save(fig, "E3_block_size.jpg")

    # fill ratios of all test bubbles, split by what the student really did
    full, empty = [], []
    for g in TRUTH[TRUTH.split == "test"].itertuples():
        r = read_sheet(cv2.imread(str(ROOT / "dataset" / "photos" / g.image)))
        for q, a in enumerate(g.answers):
            for o, v in zip("ABCD", r["ratios"][q]):
                if a != "*":
                    (full if a == o else empty).append(v)
    fig, a = plt.subplots(figsize=(9, 3.4))
    a.hist([empty, full], bins=np.linspace(0, 1, 41), stacked=True, color=["#257de0", "#f47230"], label=["empty or erased", "filled"], edgecolor="white", lw=.4)
    a.set_yscale("log"), a.axvline(BEST.fill, color="#191919", ls=":")
    a.text(BEST.fill + .01, 2, "limit", fontsize=9)
    a.set(xlabel="Ink ratio inside the bubble", ylabel="Bubbles (log scale)"), a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.72, 1))
    a.spines[["top", "right"]].set_visible(False)
    a.set_title("Filled and empty bubbles in the 16 test sheets", loc="left")
    save(fig, "fill_ratios.png")

    i = pd.read_csv(ROOT / "results" / "item_analysis.csv", keep_default_na=False)
    fig, a = plt.subplots(figsize=(13, 3.4))
    bad = i.note == "check question or key"
    a.bar(i.question, i.facility * 100, .75, color=np.where(bad, "#f47230", "#257de0"))
    a.set(xlabel="Question", ylabel="Correct answers, %", ylim=(0, 100)), a.set_xticks(range(1, 41))
    a.spines[["top", "right"]].set_visible(False), a.margins(x=.01)
    a.set_title("Item analysis: facility per question (orange: check the question or the key)", loc="left")
    save(fig, "item_analysis.png")


if __name__ == "__main__":
    main()
