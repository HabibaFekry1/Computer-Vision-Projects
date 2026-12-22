"""Tune on 8 photos, test once on 16 others.   Usage:  python src/experiments.py"""
import json
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from court import outline_points, project
from detector import Settings, detect

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
TRUTH = pd.read_csv(ROOT / "dataset" / "ground_truth.csv")
BEST = Settings()
SUCCESS_M = 0.30             # a photo counts as solved when the mean error is below 30 cm


def errors(H, G, shape):
    """Mean distance between estimated and true court lines: pixels and metres, visible part only."""
    pts = outline_points(.5)
    q = project(G, pts)
    pts, q = (a[((q > 0) & (q < (shape[1], shape[0]))).all(1)] for a in (pts, q))
    px = np.linalg.norm(project(H, pts) - q, axis=1)
    m = np.linalg.norm(project(np.linalg.inv(H), q) - pts, axis=1)
    return px.mean(), m.mean(), m.max()


def score(job):
    name, value, s, r = job
    t = time.perf_counter()
    d = detect(cv2.imread(str(ROOT / "dataset" / "photos" / r["image"])), s)
    out = dict(experiment=name, value=str(value), image=r["image"], view=r["view"], condition=r["condition"], found=d["H"] is not None,
               confidence=d["confidence"], lines=len(d["along"]) + len(d["across"]), seconds=time.perf_counter() - t)
    px, m, worst = errors(d["H"], np.array(json.loads(r["homography_metres_to_pixels"])), d["img"].shape) if out["found"] else (np.nan,) * 3
    return dict(out, error_px=px, error_m=m, worst_m=worst, success=bool(m < SUCCESS_M))


def summary(df, by):
    g = df.groupby(by, sort=False)
    ok = df[df.success].groupby(by, sort=False)
    return pd.DataFrame(dict(photos=g.size(), success_rate=g.success.mean(), median_error_px=g.error_px.median(), median_error_m=g.error_m.median(),
                             mean_error_m_when_solved=ok.error_m.mean(), seconds=g.seconds.median())).round(4)


def main():
    EXP.mkdir(exist_ok=True)
    rows = TRUTH.to_dict("records")
    tune, test = ([r for r in rows if r["split"] == s] for s in ("tune", "test"))
    plan = [("E1 white threshold", v, replace(BEST, white=v)) for v in (5, 8, 14, 22, 35)]
    plan += [("E2 top-hat size", v, replace(BEST, tophat=v)) for v in (5, 9, 13, 21, 35)]
    plan += [("E3 Hough votes", v, replace(BEST, votes=v)) for v in (20, 35, 50, 80, 120)]
    plan += [("E4 minimum line length", v, replace(BEST, min_length=v)) for v in (20, 45, 80, 130)]
    models = [("A straight lines, no refinement", replace(BEST, curves=False, refine=False)), ("B + curves", replace(BEST, refine=False)), ("C + curves + refinement", BEST)]
    plan += [("E5 matching", *m) for m in models]
    with Pool() as p:
        a = pd.DataFrame(p.map(score, [(*x, r) for x in plan for r in tune], chunksize=2))
        b = pd.DataFrame(p.map(score, [("test", *m, r) for m in models for r in test], chunksize=2))
    a.round(4).to_csv(EXP / "tuning_raw.csv", index=False)
    s = summary(a, ["experiment", "value"])
    s.to_csv(EXP / "tuning_summary.csv")
    print(s.to_string())
    b.drop(columns="experiment").rename(columns={"value": "method"}).round(4).to_csv(ROOT / "evaluation.csv", index=False)
    s = summary(b, ["value"])
    s.to_csv(EXP / "test_summary.csv")
    print(s.to_string())
    best = b[b.value == models[-1][0]]
    for by in ("condition", "view"):
        s = summary(best, [by])
        s.to_csv(EXP / f"test_by_{by}.csv")
        print(s.to_string())
    print(best[["image", "error_px", "error_m", "worst_m", "confidence", "lines", "seconds"]].round(3).to_string())


if __name__ == "__main__":
    main()
