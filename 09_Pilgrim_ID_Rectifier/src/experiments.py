"""Tune the lighting correction on cards 1-3 and test it once on cards 4-6.

    python src/experiments.py
"""
from dataclasses import replace
from multiprocessing import Pool
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from corners import rectify
from enhance import SIZE, Settings, enhance, process
from make_dataset import ROOT
from ocr import TRUTH, cer, read_fields

EXP = ROOT / "experiments"
DATA = pd.read_csv(ROOT / "dataset" / "ground_truth.csv")
START = Settings(wb="none", flatten=False, clip=0)

ROWS = [SimpleNamespace(**r) for r in DATA.to_dict("records")]


def corners_of(r):
    return np.float32([[r.tl_x, r.tl_y], [r.tr_x, r.tr_y], [r.br_x, r.br_y], [r.bl_x, r.bl_y]])


def color_error(img, card):
    """Mean colour difference (Delta E, CIE76) from the evenly lit card."""
    ref = cv2.imread(str(ROOT / "dataset" / "reference" / f"{card}.png"))
    a, b = (cv2.cvtColor(cv2.GaussianBlur(x, (0, 0), 3).astype(np.float32) / 255, cv2.COLOR_BGR2LAB) for x in (img, ref))
    return float(np.linalg.norm(a - b, axis=2).mean())


def score(job):
    """Settings are compared on cards cut out with the true corners, so that
    corner errors do not influence the choice of lighting settings."""
    name, value, s, r = job
    photo = cv2.imread(str(ROOT / "dataset" / "photos" / r.image))
    card = cv2.resize(rectify(photo, corners_of(r))[0], SIZE, interpolation=cv2.INTER_CUBIC)
    out = enhance(card, s)
    return dict(experiment=name, value=value, image=r.image, light=r.light,
                cer=cer(read_fields(out), TRUTH[r.card]), color_error=color_error(out, r.card))


def full(job):
    """Complete automatic run, including corner detection."""
    r, use_layout = job
    photo = cv2.imread(str(ROOT / "dataset" / "photos" / r.image))
    det, flat, out = process(photo, card=use_layout)
    if flat is None:
        return dict(card_layout=use_layout, image=r.image, light=r.light, split=r.split, corner_error=np.nan, cer_before=1.0, cer_after=1.0)
    err = np.linalg.norm(det.corners - corners_of(r), axis=1).mean() / np.hypot(*photo.shape[:2]) * 100
    truth = TRUTH[r.card]
    return dict(card_layout=use_layout, image=r.image, light=r.light, split=r.split, corner_error=err, confidence=det.confidence,
                cer_before=cer(read_fields(flat), truth), cer_after=cer(read_fields(out), truth),
                color_error_before=color_error(flat, r.card), color_error_after=color_error(out, r.card))


def main():
    EXP.mkdir(exist_ok=True)
    tune = [r for r in ROWS if r.split == "tune"]
    best = Settings()
    plan = [("E1 white balance", m, replace(START, wb=m)) for m in ("none", "gray_world", "white_patch")]
    plan += [("E2 white percentile", p, replace(START, wb="white_patch", percentile=p)) for p in (80, 90, 95, 99)]
    plan += [("E3 CLAHE clip (no shadow removal)", c, replace(START, wb="white_patch", clip=c)) for c in (0, 1, 2, 4, 8)]
    plan += [("E4 CLAHE tiles (no shadow removal)", t, replace(START, wb="white_patch", clip=2, tiles=t)) for t in (2, 4, 8, 16)]
    plan += [("E5 CLAHE clip after shadow removal", c, replace(best, clip=c)) for c in (0, 1, 2, 4, 8)]
    with Pool() as p:
        raw = pd.DataFrame(p.map(score, [(n, v, s, r) for n, v, s in plan for r in tune]))
        final = pd.DataFrame(p.map(full, [(r, a) for a in (True, False) for r in ROWS]))
    raw.round(4).to_csv(EXP / "tuning_raw.csv", index=False)
    s = raw.groupby(["experiment", "value"], sort=False)[["cer", "color_error"]].mean().round(4).reset_index()
    s.to_csv(EXP / "tuning_summary.csv", index=False)
    print(s.to_string())
    print(raw.pivot_table(index=["experiment", "value"], columns="light", values="cer", sort=False).round(3))
    final.round(4).to_csv(ROOT / "evaluation.csv", index=False)
    print(final.groupby("card_layout")[["corner_error", "cer_before", "cer_after"]].agg(["mean", "max"]).round(3).to_string())
    final = final[final.card_layout]
    print(final.round(3).to_string())
    print(final.groupby(["split", "light"]).mean(numeric_only=True).round(3).to_string())
    print(final.groupby("split").mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
