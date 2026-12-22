"""Build every comparison figure from the saved results and fresh pipeline runs.

Run experiments.py and evaluate.py first.   Usage:  python src/figures.py
"""
from dataclasses import replace

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import BASE, CANNY, ROOT, dataset, label
from metrics import corner_error, iou
from scanner import Config, clean_scan, detect, draw_corners, rectify

SHOTS = ROOT / "screenshots"
INK, MUTED, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": "#cccccc",
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 120, "savefig.bbox": "tight"})
DATA = {label(p): (p, c) for p, c in dataset()}


def load(doc, kind="original"):
    path, truth = DATA[doc, kind]
    return cv2.imread(str(path)), truth


def show(ax, img, title="", size=9):
    s = 900 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    ax.imshow(img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=size)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, name):
    fig.savefig(SHOTS / name)
    plt.close(fig)


def verdict(det, truth, shape):
    if det.corners is None:
        return "no page found"
    v = iou(det.corners, truth)
    return f"IoU {v:.3f} | error {corner_error(det.corners, truth, shape):.2f} % | {'pass' if v >= .9 else 'FAIL'}"


def sweep_panel(name, title, doc, kind, configs):
    """Input, then per value: edge map, detected corners and final scan."""
    img, truth = load(doc, kind)
    n = len(configs)
    fig, ax = plt.subplots(3, n + 1, figsize=(2.7 * (n + 1), 10.8))
    show(ax[0, 0], img, "Input")
    show(ax[1, 0], draw_corners(img, truth, (224, 125, 37)), "True corners")
    ax[2, 0].axis("off")
    for j, (text, cfg) in enumerate(configs, 1):
        d = detect(img, cfg)
        show(ax[0, j], d.edges, text, 10)
        show(ax[1, j], draw_corners(img, d.corners), verdict(d, truth, img.shape), 7.5)
        if d.corners is None:
            ax[2, j].axis("off")
        else:
            show(ax[2, j], clean_scan(rectify(img, d.corners)[0], cfg), "Final scan")
    fig.suptitle(f"{title}\nImage: {doc} ({kind})", fontsize=12)
    fig.tight_layout()
    save(fig, name)


def pipeline_figure():
    img, _ = load("notes_pipeline")
    d = detect(img)
    page, _ = rectify(img, d.corners)
    stages = [("1 Input", img), ("2 Gray + blur", d.blurred), ("3 Canny edges", d.edges),
              ("4 Corners", draw_corners(img, d.corners)), ("5 warpPerspective", page), ("6 Adaptive threshold", clean_scan(page))]
    fig, ax = plt.subplots(1, 6, figsize=(17, 4.2))
    for a, (t, im) in zip(ax, stages):
        show(a, im, t, 11)
    fig.tight_layout()
    save(fig, "pipeline_stages.jpg")


def before_after():
    docs = ["notebook_cover", "notes_tricks", "notes_pipeline", "assignment_page"]
    fig, ax = plt.subplots(3, 4, figsize=(12, 12.6))
    for j, doc in enumerate(docs):
        img, truth = load(doc)
        d = detect(img)
        page, _ = rectify(img, d.corners)
        show(ax[0, j], draw_corners(img, d.corners), f"{doc}\nconfidence {d.confidence:.2f}")
        show(ax[1, j], page, "Flat page")
        show(ax[2, j], clean_scan(page), "Clean scan")
    fig.tight_layout()
    save(fig, "results_original_photos.jpg")


def baseline_vs_final():
    docs = ["notebook_cover", "notes_tricks", "notes_pipeline", "assignment_page"]
    fig, ax = plt.subplots(2, 4, figsize=(12, 8.6))
    for j, doc in enumerate(docs):
        img, truth = load(doc)
        for i, (name, cfg) in enumerate([("Baseline", replace(BASE, method="contour")), ("Final", Config())]):
            d = detect(img, cfg)
            show(ax[i, j], draw_corners(img, d.corners), f"{name}\n{verdict(d, truth, img.shape)}", 8.5)
    fig.tight_layout()
    save(fig, "baseline_vs_final.jpg")


def robustness():
    kinds = ["shadow", "dim_noise", "defocus", "rotate", "tilt"]
    docs = ["notebook_cover", "notes_tricks", "notes_pipeline"]
    fig, ax = plt.subplots(3, 5, figsize=(13, 12.3))
    for i, doc in enumerate(docs):
        for j, kind in enumerate(kinds):
            img, truth = load(doc, kind)
            d = detect(img)
            show(ax[i, j], draw_corners(img, d.corners), f"{kind} | conf. {d.confidence:.2f}\n{verdict(d, truth, img.shape)}", 8)
    fig.suptitle("Final configuration on simulated variants (not new photographs)", fontsize=12)
    fig.tight_layout()
    save(fig, "robustness_simulated.jpg")


def threshold_panel():
    raw = pd.read_csv(ROOT / "experiments" / "threshold_ocr_raw.csv")
    img, truth = load("assignment_page", "dim_noise")
    page, _ = rectify(img, truth)
    blocks, Cs = (11, 21, 51, 81), (5, 10, 20)
    fig, ax = plt.subplots(len(blocks), len(Cs), figsize=(13, 6.4))
    for i, b in enumerate(blocks):
        for j, C in enumerate(Cs):
            s = clean_scan(page, Config(block_size=b, C=C))
            h, w = s.shape
            r = raw[(raw.block_size == b) & (raw.C == C) & (raw.condition == "dim_noise")].cer.item()
            show(ax[i, j], s[int(.18 * h):int(.314 * h), int(.18 * w):int(.86 * w)],
                 f"block {b}, C {C} | character error rate {r:.1%}", 10)
    fig.suptitle("E6: adaptive threshold on the low-light variant of assignment_page", fontsize=12)
    fig.tight_layout()
    save(fig, "E6_threshold.jpg")


def charts():
    s = pd.read_csv(ROOT / "experiments" / "one_at_a_time_summary.csv")
    names = {"E1_blur": "Gaussian kernel", "E2_canny": "Canny low/high",
             "E3_epsilon": "Contour epsilon", "E4_min_area": "Minimum area"}
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for a, (e, title) in zip(ax, names.items()):
        for det, color, text in (("auto", BLUE, "Hough stage on"), ("contour", ORANGE, "contour only")):
            d = s[(s.experiment == e) & (s.detector == det)]
            a.plot(d.value.astype(str), d.success_rate * 100, color=color, lw=2, marker="o", ms=8,
                   markeredgecolor="white", label=text)
        a.set_title(title, fontsize=11, loc="left")
        a.set_ylim(0, 100)
        a.grid(axis="y", color="#eeeeee")
        a.set_axisbelow(True)
        a.tick_params(axis="x", labelsize=8)
    ax[0].set_ylabel("Pages found, % of 22 images")
    ax[0].legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    save(fig, "E1_E4_success_rate.png")

    g = pd.read_csv(ROOT / "experiments" / "grid_summary.csv")
    t = g.pivot(index="blur", columns="canny_low", values="success_rate") * 100
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef5fd", "#257de0", "#0e3f7a"])
    fig, a = plt.subplots(figsize=(8, 3.6))
    a.imshow(t, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iloc[i, j]
            a.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v > 45 else INK)
    a.set_xticks(range(len(CANNY)), [f"{x}/{y}" for x, y in CANNY])
    a.set_yticks(range(len(t)), t.index)
    a.set_xticks(np.arange(-.5, len(CANNY)), minor=True)
    a.set_yticks(np.arange(-.5, len(t)), minor=True)
    a.grid(which="minor", color="white", lw=2)
    a.tick_params(which="both", length=0)
    a.spines[:].set_visible(False)
    a.set_xlabel("Canny low/high threshold")
    a.set_ylabel("Gaussian kernel")
    a.set_title("E5: pages found, % of 22 images", fontsize=11, loc="left")
    save(fig, "E5_grid.png")


def main():
    SHOTS.mkdir(exist_ok=True)
    pipeline_figure()
    before_after()
    baseline_vs_final()
    robustness()
    sweep_panel("E1_blur.jpg", "E1: Gaussian kernel (Canny 50/150)", "notebook_cover", "rotate",
                [(f"kernel {b}", replace(BASE, blur=b)) for b in (3, 5, 7, 9)])
    sweep_panel("E2_canny.jpg", "E2: Canny thresholds (kernel 5)", "notebook_cover", "original",
                [(f"Canny {a}/{b}", replace(BASE, canny_low=a, canny_high=b)) for a, b in CANNY if (a, b) != (75, 200)])
    sweep_panel("E3_epsilon.jpg", "E3: contour epsilon (contour detector only)", "assignment_page", "original",
                [(f"epsilon {e:.0%}", replace(BASE, epsilon=e, method="contour")) for e in (.01, .02, .03, .05)])
    sweep_panel("E4_min_area.jpg", "E4: minimum page area (contour detector only)", "assignment_page", "original",
                [(f"min. area {a:.0%}", replace(BASE, min_area=a, method="contour")) for a in (.05, .10, .20, .40)])
    threshold_panel()
    charts()
    print("Figures saved to", SHOTS)


if __name__ == "__main__":
    main()
