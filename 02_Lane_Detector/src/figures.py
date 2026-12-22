"""Comparison figures.   Usage:  python src/figures.py   (after experiments.py)"""
from dataclasses import replace

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments import ROOT, night
from lanes import H, W, LaneTracker, Settings, draw, trapezoid

OUT, BEST = ROOT / "screenshots", Settings()
BLUE, ORANGE = "#257de0", "#f47230"


def frames(video, start, count):
    cap = cv2.VideoCapture(str(ROOT / "dataset" / "videos" / f"{video}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for _ in range(count):
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    return out


def track(fs, s):
    t = LaneTracker(s)
    return [t.update(f) for f in fs]


def show(ax, img, title=""):
    img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    ax.imshow(img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=9), ax.axis("off")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    fs = frames("challenge", 90, 21)
    r = track(fs, BEST)[-1]
    seg = r["frame"].copy()
    for side, c in zip(r["sides"], ((255, 120, 30), (30, 140, 255))):
        for x1, y1, x2, y2 in side:
            cv2.line(seg, (int(x1), int(y1)), (int(x2), int(y2)), c, 3, cv2.LINE_AA)
    roi = cv2.polylines(cv2.cvtColor(r["edges"], cv2.COLOR_GRAY2BGR), [trapezoid(BEST)], True, (0, 200, 255), 4)
    fig, ax = plt.subplots(2, 3, figsize=(14, 5.8))
    for a, (t, i) in zip(ax.ravel(), [("1 Frame", r["frame"]), ("2 Paint channel", r["base"]), ("3 Canny edges and trapezoid", roi),
                                      ("4 Edges inside the trapezoid", r["masked"]), ("5 Hough segments: left, right", seg), ("6 Result", draw(r))]):
        show(a, i, t)
    save(fig, "pipeline_stages.jpg")

    fig, ax = plt.subplots(3, 4, figsize=(17, 8))
    day = fs
    dark = [night(f, np.random.default_rng(i)) for i, f in enumerate(fs)]
    for j, (name, seq, paint) in enumerate((("day, gray", day, False), ("day, paint channel", day, True), ("night, gray", dark, False), ("night, paint channel", dark, True))):
        r = track(seq, replace(BEST, paint=paint))[-1]
        show(ax[0, j], r["base"], name), show(ax[1, j], r["masked"], "edges"), show(ax[2, j], draw(r), "result")
    save(fig, "E0_input_channel.jpg")

    fig, ax = plt.subplots(2, 5, figsize=(20, 5))
    for j, (a, b) in enumerate(((20, 60), (30, 90), (50, 150), (100, 200), (150, 300))):
        r = track(fs, replace(BEST, canny_low=a, canny_high=b))[-1]
        show(ax[0, j], r["masked"], f"Canny {a}/{b}"), show(ax[1, j], draw(r))
    save(fig, "E1_canny.jpg")
    fig, ax = plt.subplots(1, 4, figsize=(18, 2.9))
    for a, v in zip(ax, (.55, .61, .65, .70)):
        r = track(fs, replace(BEST, roi_top=v))[-1]
        show(a, cv2.polylines(draw(r), [trapezoid(replace(BEST, roi_top=v))], True, (0, 220, 255), 3), f"top of trapezoid {v}")
    save(fig, "E3_trapezoid.jpg")

    fs = frames("challenge", 0, 250)
    fig, a = plt.subplots(figsize=(12, 3.4))
    for alpha, c, lw, l in ((1.0, ORANGE, 1, "no smoothing"), (BEST.alpha, BLUE, 2.2, f"smoothing, alpha {BEST.alpha}")):
        x = [np.nan if q["right"] is None else np.polyval(q["right"], 490) for q in track(fs, replace(BEST, alpha=alpha, hold=0 if alpha == 1 else BEST.hold))]
        a.plot(x, color=c, lw=lw, label=l)
    a.set(xlabel="Frame of challenge.mp4", ylabel="Right line, x in pixels"), a.legend(frameon=False)
    a.spines[["top", "right"]].set_visible(False), a.grid(axis="y", color="#eee")
    a.set_title("E6: position of the right line over time", loc="left")
    save(fig, "E6_smoothing.png")


if __name__ == "__main__":
    main()
