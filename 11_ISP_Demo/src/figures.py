"""Comparison figures.   Usage:  python src/figures.py"""
from dataclasses import replace

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments import BEST, PHOTOS, ROOT, psnr, reference
from isp import LIGHTS, bayer_masks, gamma_encode, run, simulate_raw, to_8bit

OUT = ROOT / "screenshots"
IMG = {p.stem: cv2.imread(str(p)) for p in PHOTOS}


def show(ax, bgr, title="", crisp=False):
    ax.imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else bgr, cmap="gray", interpolation="nearest" if crisp else "antialiased")
    ax.set_title(title, fontsize=9), ax.axis("off")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight")
    plt.close(fig)


def mosaic_color(raw):
    """Show each RAW pixel in the colour of its filter."""
    m = np.stack(bayer_masks(raw.shape), -1)
    return to_8bit(gamma_encode((raw[..., None] / 1023) * m))


def main():
    OUT.mkdir(exist_ok=True)
    img = IMG["notebook_cover"]
    raw, ideal = simulate_raw(img, "lamp")
    r = run(raw, BEST, ideal)
    y, x = 380, 480
    fig, ax = plt.subplots(2, 6, figsize=(19, 7.4), height_ratios=[1.33, 1])
    items = [("1 RAW mosaic", to_8bit(np.repeat(r["raw"][..., None], 3, 2)), mosaic_color(raw)), ("2 Black level", to_8bit(np.repeat(r["black"][..., None], 3, 2)), None),
             ("3 Demosaicing", to_8bit(r["demosaic"]), None), ("4 White balance", to_8bit(r["wb"]), None), ("5 Gamma (result)", to_8bit(r["gamma"]), None), ("Original photo", reference(img), None)]
    for j, (t, full, zoom) in enumerate(items):
        show(ax[0, j], full, t)
        show(ax[1, j], (full if zoom is None else zoom)[y:y + 60, x:x + 60], "zoom: filter colours" if j == 0 else "zoom", True)
    save(fig, "pipeline_stages.jpg")

    img = IMG["notes_pipeline"]
    raw, ideal = simulate_raw(img, "daylight")
    ref = reference(img)
    y, x = 208, 210
    fig, ax = plt.subplots(1, 5, figsize=(19, 4.3))
    show(ax[0], ref[y:y + 90, x:x + 90], "original", True)
    for a, (n, s) in zip(ax[1:], (("nearest", replace(BEST, demosaic="nearest", wb="camera")), ("bilinear", replace(BEST, demosaic="bilinear", wb="camera")),
                                  ("Malvar", replace(BEST, wb="camera")), ("Malvar, balanced first", replace(BEST, wb="camera", wb_first=True)))):
        o = to_8bit(run(raw, s, ideal)["gamma"])
        show(a, o[y:y + 90, x:x + 90], f"{n} | PSNR {psnr(o, ref):.1f} dB", True)
    fig.suptitle("E2 and E7: demosaicing, zoomed (whole-image PSNR)", fontsize=11)
    save(fig, "E2_E7_demosaicing.jpg")

    img = IMG["notebook_cover"]
    fig, ax = plt.subplots(3, 5, figsize=(15, 12))
    for i, light in enumerate(LIGHTS):
        raw, ideal = simulate_raw(img, light)
        for j, m in enumerate(("none", "gray_world", "white_patch", "shades_of_gray", "camera")):
            o = to_8bit(run(raw, replace(BEST, wb=m), ideal)["gamma"])
            show(ax[i, j], o, f"{light}: {m if m != 'camera' else 'true gains'} | {psnr(o, reference(img)):.1f} dB")
    save(fig, "E3_white_balance.jpg")

    fig, ax = plt.subplots(2, 4, figsize=(16, 9))
    raw, ideal = simulate_raw(IMG["fabric"], "daylight")
    for a, v in zip(ax[0], (0, 32, 64, 96)):
        o = to_8bit(run(raw, replace(BEST, wb="camera", black=v), ideal)["gamma"])
        show(a, o, f"E1: black level {v} | {psnr(o, reference(IMG['fabric'])):.1f} dB")
    for a, v in zip(ax[1], (1.0, 1.8, 2.2, 2.6)):
        o = to_8bit(run(raw, replace(BEST, wb="camera", gamma=v), ideal)["gamma"])
        show(a, o, f"E5: gamma {v} | {psnr(o, reference(IMG['fabric'])):.1f} dB")
    save(fig, "E1_E5_black_level_gamma.jpg")

    fig, ax = plt.subplots(2, 4, figsize=(15, 10))
    for a, (n, im) in zip(ax.T, IMG.items()):
        raw, ideal = simulate_raw(im, "lamp")
        o = to_8bit(run(raw, replace(BEST, wb_first=True), ideal)["gamma"])
        show(a[0], mosaic_color(raw), f"{n}: RAW under lamp light"), show(a[1], o, f"ISP result | {psnr(o, reference(im)):.1f} dB")
    save(fig, "results.jpg")


if __name__ == "__main__":
    main()
