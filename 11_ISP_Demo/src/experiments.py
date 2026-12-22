"""Compare ISP settings with the original photos.   Usage:  python src/experiments.py"""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

from isp import LIGHTS, Settings, run, simulate_raw, to_8bit

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
PHOTOS = sorted((ROOT / "dataset" / "photos").glob("*.png"))
BEST = Settings()
SCALE = .95                    # exposure used in simulate_raw


def reference(img):
    """The photo at the exposure of the simulated sensor, so only ISP errors are measured."""
    return to_8bit(((img[..., ::-1] / 255.0) ** 2.2 * SCALE) ** (1 / 2.2))


def psnr(a, b):
    """Peak signal-to-noise ratio in dB. Higher is better; above 40 dB is hard to see."""
    return float(10 * np.log10(255 ** 2 / max(np.mean((a.astype(float) - b.astype(float)) ** 2), 1e-9)))


def ssim(a, b):
    """Structural similarity, 0 to 1. Compares local structure instead of single pixels."""
    return float(structural_similarity(a, b, channel_axis=2))


def angle(gains, ideal):
    """Angle in degrees between estimated and true light colour. 0 is perfect."""
    a, b = 1 / np.asarray(gains), 1 / np.asarray(ideal)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def false_color(out, ref):
    """Mean colour error next to strong edges, where demosaicing fails first."""
    e = cv2.dilate(cv2.Canny(ref, 80, 200), np.ones((3, 3), np.uint8)) > 0
    a, b = (cv2.cvtColor(x, cv2.COLOR_BGR2LAB).astype(float)[..., 1:] for x in (out, ref))
    return float(np.linalg.norm(a - b, axis=2)[e].mean())


def main():
    EXP.mkdir(exist_ok=True)
    rows = []
    perfect = replace(BEST, wb="camera")          # true gains: isolates the other stages

    def test(name, value, s, noise=1.0, lights=("daylight",)):
        for f in PHOTOS:
            img = cv2.imread(str(f))
            for light in lights:
                raw, ideal = simulate_raw(img, light, noise)
                r = run(raw, s, ideal)
                out, ref = to_8bit(r["gamma"]), reference(img)
                rows.append(dict(experiment=name, value=str(value), photo=f.stem, light=light, psnr=psnr(out, ref), ssim=ssim(out, ref),
                                 edge_color_error=false_color(out, ref), light_angle_deg=angle(r["gains"], ideal)))

    for v in (0, 32, 64, 96):
        test("E1 black level (true 64)", v, replace(perfect, black=v))
    for v in ("nearest", "bilinear", "malvar"):
        test("E2 demosaicing", v, replace(perfect, demosaic=v))
    for v in ("none", "gray_world", "white_patch", "shades_of_gray"):
        test("E3 white balance", v, replace(BEST, wb=v), lights=LIGHTS)
    for v in (1, 2, 4, 6, 10, 20):
        test("E4 norm p", v, replace(BEST, p=v), lights=LIGHTS)
    for v in (1.0, 1.8, 2.2, 2.6):
        test("E5 gamma (true 2.2)", v, replace(perfect, gamma=v))
    for v in (0, 1, 3, 6):
        for d in ("bilinear", "malvar"):
            test("E6 noise level", f"{v}, {d}", replace(perfect, demosaic=d), noise=v)
    for order in (False, True):
        for m in ("bilinear", "malvar"):
            test("E7 order", f"{'balance, then demosaic' if order else 'demosaic, then balance'}, {m}", replace(perfect, demosaic=m, wb_first=order), lights=LIGHTS)
    d = pd.DataFrame(rows)
    d.round(4).to_csv(EXP / "all_results.csv", index=False)
    s = d.groupby(["experiment", "value"], sort=False)[["psnr", "ssim", "edge_color_error", "light_angle_deg"]].mean().round(3)
    s.to_csv(EXP / "summary.csv")
    print(s.to_string())
    w = d[d.experiment == "E3 white balance"].pivot_table(index="photo", columns="value", values="light_angle_deg").round(2)
    w.to_csv(EXP / "white_balance_by_photo.csv")
    print(w)
    # complete pipeline: worst to best choice at each stage
    rows.clear()
    base = Settings(black=0, demosaic="nearest", wb="none", gamma=1.0)
    steps = [("no processing", base), ("+ black level", replace(base, black=64)), ("+ Malvar demosaicing", replace(base, black=64, demosaic="malvar")),
             ("+ white balance", replace(BEST, gamma=1.0)), ("+ gamma (complete catalog pipeline)", BEST),
             ("complete, balance before demosaicing", replace(BEST, wb_first=True))]
    for n, x in steps:
        test("pipeline", n, x, lights=LIGHTS)
    d = pd.DataFrame(rows).drop(columns="experiment").rename(columns={"value": "stage"})
    d.round(4).to_csv(ROOT / "evaluation.csv", index=False)
    print(d.groupby("stage", sort=False)[["psnr", "ssim"]].mean().round(3))


if __name__ == "__main__":
    main()
