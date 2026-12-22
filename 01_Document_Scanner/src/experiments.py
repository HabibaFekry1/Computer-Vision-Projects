"""Run every hyperparameter experiment and write the measured results as CSV.

    python src/experiments.py          (a few minutes)

E1-E4  one parameter at a time, all others at their default
E5     blur x Canny grid, checked with leave-one-document-out validation
E6     adaptive-threshold grid, scored by OCR character error rate
"""
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from make_variants import read_truth
from metrics import cer, corner_error, iou
from scanner import Config, clean_scan, detect, rectify

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments"
BASE = Config(blur=5, canny_low=50, canny_high=150, epsilon=0.02, min_area=0.10)  # starting point
SUCCESS_IOU = 0.90            # fixed before running anything
CANNY = [(10, 30), (20, 60), (30, 90), (50, 150), (75, 200), (100, 200), (150, 300)]
SWEEPS = {
    "E1_blur": [dict(blur=b) for b in (3, 5, 7, 9)],
    "E2_canny": [dict(canny_low=a, canny_high=b) for a, b in CANNY],
    "E3_epsilon": [dict(epsilon=e) for e in (0.01, 0.02, 0.03, 0.05)],
    "E4_min_area": [dict(min_area=a) for a in (0.05, 0.10, 0.20, 0.40)],
}
HEADER_TEXT = """CSE Department – Faculty of Engineering - MSA
Fall 2026
CSE381/CSE5636- Advanced AI ( Computer Vision)
Assignment No (1)
Course Instructor Dr. Ghada Abdelhady
TA: Eng. Youmna Muhammad"""


def dataset():
    d = ROOT / "dataset"
    items = [(d / "original" / n, c) for n, c in read_truth(d / "ground_truth.csv").items()]
    return items + [(d / "simulated" / n, c) for n, c in read_truth(d / "ground_truth_simulated.csv").items()]


def label(path):
    doc, _, kind = path.stem.partition("__")
    return doc, kind or "original"


def evaluate(job):
    """Run one configuration on one image."""
    path, truth, cfg, tag = job
    img = cv2.imread(str(path))
    t = cv2.getTickCount()
    det = detect(img, cfg)
    ms = (cv2.getTickCount() - t) / cv2.getTickFrequency() * 1000
    doc, kind = label(path)
    overlap = iou(det.corners, truth)
    return dict(tag, document=doc, condition=kind, detector=cfg.method, used=det.method,
                corner_error=corner_error(det.corners, truth, img.shape), iou=overlap,
                success=overlap >= SUCCESS_IOU, confidence=det.confidence,
                warned=bool(det.warnings), ms=ms)


def run(jobs):
    with Pool() as p:
        return pd.DataFrame(p.map(evaluate, jobs, chunksize=4))


def summarise(df, by):
    # Median is used for the corner error because one failure can be 40 % off.
    return (df.groupby(by, sort=False)
            .agg(images=("iou", "size"), success_rate=("success", "mean"), mean_iou=("iou", "mean"),
                 median_corner_error=("corner_error", "median"), ms=("ms", "median"))
            .round(4).reset_index())


def pick(summary):
    """Selection rule: highest success rate, then highest mean IoU."""
    return summary.sort_values(["success_rate", "mean_iou"], ascending=False, kind="stable").iloc[0]




def ocr_experiment():
    import pytesseract
    rows = []
    for path, truth in dataset():
        doc, kind = label(path)
        if doc != "assignment_page" or kind not in ("original", "shadow", "dim_noise", "defocus"):
            continue
        page, _ = rectify(cv2.imread(str(path)), truth)

        def score(binary, name, block, C):
            h, w = binary.shape
            head = binary[int(.180 * h):int(.314 * h), int(.18 * w):int(.86 * w)]
            head = cv2.resize(head, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            head = cv2.copyMakeBorder(head, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)
            text = pytesseract.image_to_string(head, lang="eng", config="--psm 6")
            rows.append(dict(method=name, block_size=block, C=C, condition=kind,
                             cer=round(cer(text, HEADER_TEXT), 4), text=" | ".join(text.split("\n")).strip()))

        for block in (11, 21, 31, 51, 81):
            for C in (5, 10, 15, 20):
                score(clean_scan(page, Config(block_size=block, C=C)), "adaptive", block, C)
        g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        s = 1600 / max(g.shape)
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        score(cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], "global Otsu", 0, 0)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    data = dataset()

    jobs = []
    for name, settings in SWEEPS.items():
        for change in settings:
            for method in ("contour", "auto"):
                cfg = replace(BASE, method=method, **change)
                value = "/".join(str(v) for v in change.values())
                jobs += [(p, c, cfg, dict(experiment=name, value=value)) for p, c in data]
    one = run(jobs)
    one.round(4).to_csv(OUT / "one_at_a_time_raw.csv", index=False)
    s = summarise(one, ["experiment", "value", "detector"])
    s.to_csv(OUT / "one_at_a_time_summary.csv", index=False)
    print(s.to_string())

    jobs = [(p, c, replace(BASE, blur=b, canny_low=lo, canny_high=hi), dict(blur=b, canny_low=lo, canny_high=hi))
            for b in (3, 5, 7, 9) for lo, hi in CANNY for p, c in data]
    grid = run(jobs)
    keys = ["blur", "canny_low", "canny_high"]
    grid.round(4).to_csv(OUT / "grid_raw.csv", index=False)
    gs = summarise(grid, keys)
    gs.to_csv(OUT / "grid_summary.csv", index=False)
    print(gs.to_string())
    print("Best on all images:\n", pick(gs))

    folds = []
    for doc in grid.document.unique():
        best = pick(summarise(grid[grid.document != doc], keys))
        held = grid[(grid.document == doc) & (grid[keys] == best[keys].astype(int)).all(axis=1)]
        folds.append(dict(held_out=doc, **{k: int(best[k]) for k in keys}, images=len(held),
                          success_rate=held.success.mean(), mean_iou=held.iou.mean(),
                          median_corner_error=held.corner_error.median()))
    folds = pd.DataFrame(folds).round(4)
    folds.to_csv(OUT / "leave_one_document_out.csv", index=False)
    print(folds.to_string())

    ocr = ocr_experiment()
    ocr.to_csv(OUT / "threshold_ocr_raw.csv", index=False)
    print(ocr.pivot_table(index=["method", "block_size", "C"], columns="condition", values="cer",
                          margins=True).round(3).to_string())


if __name__ == "__main__":
    main()
