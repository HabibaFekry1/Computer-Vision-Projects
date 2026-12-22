"""Calibration study, tuning on 8 photos and one test on 16 others.

    python src/experiments.py
"""
import json
from dataclasses import replace
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from calibrate import ROOT, calibrate, find_boards, load_camera
from sizer import Settings, measure

EXP = ROOT / "experiments"
TRUTH = pd.read_csv(ROOT / "dataset" / "ground_truth.csv", keep_default_na=False)
BEST = Settings()


def calibration_study():
    true = json.loads((ROOT / "dataset" / "true_camera.json").read_text())
    boards, size = find_boards(ROOT / "dataset" / "calibration", 9, 6)
    boards = list(boards.values())
    rows = []
    for n in (3, 5, 8, len(boards)):
        err, K, dist = calibrate(boards[:n], size, 9, 6, 25)
        rows.append(dict(camera="simulated", photos=n, reprojection_error_px=err, focal_px=K[0, 0],
                         focal_error_percent=abs(K[0, 0] / true["K"][0][0] - 1) * 100, k1=dist[0]))
    (ROOT / "camera.json").write_text(json.dumps(dict(K=K.tolist(), dist=dist.tolist(), size=size, error=err), indent=1))
    boards, size = find_boards(ROOT / "dataset" / "calibration_real", 9, 6)
    err, K, dist = calibrate(list(boards.values()), size, 9, 6, 25)
    rows.append(dict(camera="real (OpenCV sample photos)", photos=len(boards), reprojection_error_px=err, focal_px=K[0, 0], k1=dist[0]))
    return pd.DataFrame(rows)


def score(job):
    name, value, s, undistort, image = job
    K, dist = load_camera()
    t = TRUTH[TRUTH.image == image]
    # Without undistortion the centre positions move by up to about 40 px.
    items, _ = measure(cv2.imread(str(ROOT / "dataset" / "photos" / image)), K, dist if undistort else None, s)
    pts = t[["x", "y"]].to_numpy(np.float64)
    if undistort:
        pts = cv2.undistortPoints(pts.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    out = []
    for g, p in zip(t.itertuples(), pts):
        d = [np.hypot(i["x"] - p[0], i["y"] - p[1]) for i in items or []]
        i = items[int(np.argmin(d))] if d and min(d) < 45 else None
        out.append(dict(experiment=name, value=value, image=image, condition=g.condition, kind=g.kind, stage=g.stage,
                        length_mm=g.length_mm, width_mm=g.width_mm, found=i is not None, extra=len(items or []) - len(t),
                        measured_length=i["length"] if i else np.nan, measured_width=i["width"] if i else np.nan,
                        measured_stage=i["stage"] if i and g.stage else ""))
    return out


def summary(df, by):
    df = df.assign(el=(df.measured_length - df.length_mm).abs(), ew=(df.measured_width - df.width_mm).abs(),
                   bias=df.measured_width - df.width_mm)
    df["pl"], df["pw"] = df.el / df.length_mm * 100, df.ew / df.width_mm * 100
    g = df.groupby(by, sort=False)
    return pd.DataFrame(dict(items=g.size(), found=g.found.mean(), MAE_length_mm=g.el.mean(), MAE_width_mm=g.ew.mean(),
                             length_error_percent=g.pl.mean(), width_error_percent=g.pw.mean(), width_bias_mm=g["bias"].mean(),
                             worst_mm=g[["el", "ew"]].max().max(axis=1))).round(3)


def main():
    EXP.mkdir(exist_ok=True)
    cal = calibration_study()
    cal.round(4).to_csv(EXP / "calibration.csv", index=False)
    print(cal.round(3).to_string())
    tune, test = (TRUTH[TRUTH.split == s].image.unique() for s in ("tune", "test"))
    plan = [("E1 segmentation", v, replace(BEST, segment=v), True) for v in ("gray_otsu", "color_otsu", "grabcut")]
    plan += [("E2 brightness weight", v, replace(BEST, light_weight=v), True) for v in (0, .1, .3, .6, 1.0)]
    plan += [("E3 opening kernel", v, replace(BEST, opening=v), True) for v in (3, 5, 9, 15, 25)]
    plan += [("E4 Gaussian kernel", v, replace(BEST, blur=v), True) for v in (3, 5, 9, 15)]
    methods = [("A flat plane, no undistortion", replace(BEST, size="plane"), False), ("B flat plane", replace(BEST, size="plane"), True),
               ("C height formula", replace(BEST, size="sphere"), True), ("D 3D ellipsoid fit", BEST, True)]
    plan += [("E5 size model", *m) for m in methods]
    with Pool() as p:
        a = pd.DataFrame(sum(p.map(score, [(*x, i) for x in plan for i in tune]), []))
        b = pd.DataFrame(sum(p.map(score, [("test", *m, i) for m in methods for i in test]), []))
    a.round(3).to_csv(EXP / "tuning_raw.csv", index=False)
    s = summary(a, ["experiment", "value"])
    s.to_csv(EXP / "tuning_summary.csv")
    print(s.to_string())
    b.drop(columns="experiment").rename(columns={"value": "method"}).round(3).to_csv(ROOT / "evaluation.csv", index=False)
    s = summary(b, ["value"])
    s.to_csv(EXP / "test_summary.csv")
    print(s.to_string())
    best = b[b.value == methods[-1][0]]
    for by in ("condition", "kind"):
        s = summary(best, [by])
        s.to_csv(EXP / f"test_by_{by}.csv")
        print(s.to_string())
    r = best[(best.stage != "") & best.found]
    print("tomato stage correct:", (r.stage == r.measured_stage).sum(), "of", len(r))


if __name__ == "__main__":
    main()
