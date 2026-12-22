"""Comparison figures.   Usage:  python src/figures.py   (after experiments.py)"""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from corners import draw_corners, rectify
from enhance import SIZE, Settings, clahe, flatten_light, process, white_balance
from experiments import ROOT, ROWS, corners_of

OUT = ROOT / "screenshots"
RAW = pd.read_csv(ROOT / "experiments" / "tuning_raw.csv")


def show(ax, img, title=""):
    s = 700 / max(img.shape[:2])
    ax.imshow(cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def photo(name):
    r = next(r for r in ROWS if r.image == name)
    return cv2.imread(str(ROOT / "dataset" / "photos" / name)), r


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def panel(name, title, image, experiment, items):
    img, r = photo(image)
    flat = cv2.resize(rectify(img, corners_of(r))[0], SIZE)
    fig, ax = plt.subplots(1, len(items) + 1, figsize=(3.6 * (len(items) + 1), 3))
    show(ax[0], img, "Input")
    for a, (label, f) in zip(ax[1:], items):
        d = RAW[(RAW.experiment == experiment) & (RAW.value == str(label)) & (RAW.image == image)].iloc[0]
        show(a, f(flat), f"{label} | CER {d.cer:.1%} | colour error {d.color_error:.1f}")
    fig.suptitle(f"{title}  ({image})", fontsize=11)
    save(fig, name)


def main():
    OUT.mkdir(exist_ok=True)
    RAW["value"] = RAW.value.astype(str)
    img, r = photo("card5_mixed.jpg")
    det, flat, final = process(img)
    wb = white_balance(flat)
    fig, ax = plt.subplots(1, 6, figsize=(20, 3))
    for a, (t, i) in zip(ax, [("1 Photo", img), ("2 Corners", draw_corners(img, det.corners)), ("3 Rectified", flat),
                              ("4 White balance", wb), ("5 Shadow removal", flatten_light(wb)), ("6 CLAHE (final)", final)]):
        show(a, i, t)
    save(fig, "pipeline_stages.jpg")

    ev = pd.read_csv(ROOT / "evaluation.csv")
    ev = ev[ev.card_layout]
    names = [f"card{c}_{l}.jpg" for c in (4, 5, 6) for l in ("shadow", "mixed")]
    fig, ax = plt.subplots(3, 6, figsize=(20, 9))
    for j, n in enumerate(names):
        img, _ = photo(n)
        det, flat, out = process(img)
        e = ev[ev.image == n].iloc[0]
        show(ax[0, j], draw_corners(img, det.corners), f"{n}\ncorner error {e.corner_error:.2f} %")
        show(ax[1, j], flat, f"Rectified | CER {e.cer_before:.1%}")
        show(ax[2, j], out, f"Corrected | CER {e.cer_after:.1%}")
    save(fig, "results_test_cards.jpg")

    base = Settings()
    panel("E1_white_balance.jpg", "E1: white balance", "card1_warm.jpg", "E1 white balance",
          [(m, lambda c, m=m: white_balance(c, m)) for m in ("none", "gray_world", "white_patch")])
    panel("E3_clahe_only.jpg", "E3: CLAHE clip limit without shadow removal", "card3_shadow.jpg", "E3 CLAHE clip (no shadow removal)",
          [(k, lambda c, k=k: clahe(white_balance(c), k)) for k in (0, 1, 2, 4, 8)])
    panel("E5_clahe_after_shadow_removal.jpg", "E5: CLAHE clip limit after shadow removal", "card3_mixed.jpg", "E5 CLAHE clip after shadow removal",
          [(k, lambda c, k=k: clahe(flatten_light(white_balance(c)), k, base.tiles)) for k in (0, 1, 2, 4, 8)])


if __name__ == "__main__":
    main()
