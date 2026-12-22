"""Tune on 12 photos, then test once on 18 others.   Usage:  python src/experiments.py"""
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from coins import VALUE, Settings, count_coins

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
TRUTH = pd.read_csv(ROOT / "dataset" / "ground_truth.csv")
BEST = Settings()


def score(job):
    name, value, s, image = job
    t = TRUTH[TRUTH.image == image]
    found, total, _ = count_coins(cv2.imread(str(ROOT / "dataset" / "photos" / image)), s)
    left, hit, right = list(t.itertuples()), 0, 0
    for c in found or []:                                   # match each circle to the nearest true coin
        if not left:
            break
        d = [np.hypot(c["x"] - g.x, c["y"] - g.y) for g in left]
        i = int(np.argmin(d))
        if d[i] < 40:
            g = left.pop(i)
            hit += 1
            right += g.coin == c["coin"]
    n, value_true = len(found or []), sum(VALUE[c] for c in t.coin)
    return dict(experiment=name, value=value, image=image, condition=t.condition.iloc[0], true=len(t), found=n,
                matched=hit, classified=right, true_value=value_true, found_value=total,
                value_error=abs(total - value_true), exact=n == len(t) == hit == right)


def summary(df, by):
    g = df.groupby(by, sort=False)[["true", "found", "matched", "classified", "value_error", "exact"]].agg(
        dict(true="sum", found="sum", matched="sum", classified="sum", value_error="mean", exact="mean"))
    g["recall"] = g.matched / g.true
    g["precision"] = g.matched / g.found.clip(lower=1)
    g["denomination_accuracy"] = g.classified / g.matched.clip(lower=1)
    return g[["recall", "precision", "denomination_accuracy", "value_error", "exact"]].rename(
        columns=dict(value_error="mean_value_error_EGP", exact="photos_fully_correct")).round(4)


def main():
    EXP.mkdir(exist_ok=True)
    tune, test = (TRUTH[TRUTH.split == s].image.unique() for s in ("tune", "test"))
    plan = [("E1 votes (param2)", v, replace(BEST, param2=v)) for v in (15, 20, 25, 30, 40, 50, 60)]
    plan += [("E2 Gaussian kernel", v, replace(BEST, blur=v)) for v in (3, 5, 7, 11, 15)]
    plan += [("E3 minimum distance", v, replace(BEST, min_dist=v)) for v in (.3, .6, .85, 1.0, 1.2)]
    plan += [("E4 Canny (param1)", v, replace(BEST, param1=v)) for v in (60, 120, 200, 300)]
    methods = [("A radius from Hough", replace(BEST, refine=False, color=False)), ("B refined radius", replace(BEST, color=False)),
               ("C Hough radius + colour", replace(BEST, refine=False)), ("D refined radius + colour", BEST)]
    plan += [("E5 classification", n, s) for n, s in methods]
    plan += [("E6 calibration error", f"{e:+.0%} {'with' if c else 'without'} colour", replace(BEST, size_error=e, color=c))
             for e in (-.06, -.04, .04, .06) for c in (False, True)]
    with Pool() as p:
        a = pd.DataFrame(p.map(score, [(n, v, s, i) for n, v, s in plan for i in tune]))
        b = pd.DataFrame(p.map(score, [("test", n, s, i) for n, s in methods for i in test]))
    a.to_csv(EXP / "tuning_raw.csv", index=False)
    s = summary(a, ["experiment", "value"])
    s.to_csv(EXP / "tuning_summary.csv")
    print(s.to_string())
    b.rename(columns={"value": "method"}).drop(columns="experiment").to_csv(ROOT / "evaluation.csv", index=False)
    s = summary(b, ["value"])
    s.to_csv(EXP / "test_summary.csv")
    print(s.to_string())
    s = summary(b[b.value == methods[-1][0]], ["condition"])
    s.to_csv(EXP / "test_by_condition.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
