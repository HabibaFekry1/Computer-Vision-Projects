"""Measure matching, alignment and blending.   Usage:  python src/experiments.py

Alignment is tested on series cut from my own photos, where the true homographies are
known. Seeds 0-2 are for tuning, seeds 10-13 for the test.
"""
from dataclasses import replace
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from get_data import DATA, ROOT, simulated_series, sources
from stitcher import Settings, all_pairs, chain, find_features, spanning_tree, stitch, weights

EXP = ROOT / "experiments"
BEST = Settings()
SRC = None


def alignment(job):
    """Align one simulated series and compare neighbouring photos with the truth."""
    global SRC
    SRC = SRC or sources()
    name, value, s, overlap, source, seed = job
    views, Hs = simulated_series(SRC[source], overlap, seed)
    order = np.random.default_rng(seed + 5).permutation(4)
    views, Hs = [views[i] for i in order], [Hs[i] for i in order]
    t = cv2.getTickCount()
    pairs = all_pairs([find_features(v, s) for v in views], s)
    start, links, used = spanning_tree(4, pairs)
    sec = (cv2.getTickCount() - t) / cv2.getTickFrequency()
    linked = {e: r for e, r in pairs.items() if e[1] in links[e[0]]}
    base = dict(experiment=name, value=str(value), source=source, seed=seed, photos_linked=len(used), seconds=sec,
                matches=np.mean([r["matches"] for r in linked.values()]) if linked else 0,
                inlier_ratio=np.mean([r["ratio"] for r in linked.values()]) if linked else np.nan,
                inlier_rmse=np.mean([r["rmse"] for r in linked.values()]) if linked else np.nan)
    if len(used) < 4:
        return dict(base, true_error=np.nan, success=False)
    T = chain(start, links, lambda i, j: pairs[i, j]["H"] if (i, j) in pairs else np.linalg.inv(pairs[j, i]["H"]))
    pos = np.argsort(order)
    h, w = views[0].shape[:2]
    grid = np.float32([[[x, y] for x in np.linspace(0, w, 12) for y in np.linspace(0, h, 9)]])
    err = []
    for a, b in zip(pos[:-1], pos[1:]):
        want = cv2.perspectiveTransform(grid, Hs[b] @ np.linalg.inv(Hs[a]))[0]
        got = cv2.perspectiveTransform(grid, np.linalg.inv(T[b]) @ T[a])[0]
        ok = (want[:, 0] > 0) & (want[:, 1] > 0) & (want[:, 0] < w) & (want[:, 1] < h)
        err.append(np.linalg.norm(want - got, axis=1)[ok].mean())
    return dict(base, true_error=float(np.mean(err)), success=max(err) < 3)


def summary(df):
    g = df.groupby(["experiment", "value"], sort=False)
    return g[["success", "true_error", "inlier_ratio", "inlier_rmse", "matches", "seconds"]].agg(
        dict(success="mean", true_error="median", inlier_ratio="mean", inlier_rmse="mean", matches="mean", seconds="median")).round(3)


def seam_visibility(r, pano):
    """Extra brightness step at photo borders compared with places 8 pixels away."""
    g = cv2.GaussianBlur(cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / 8
    covers, k = np.stack(r["covers"]), np.ones((3, 3), np.uint8)
    inside = cv2.erode((covers.max(0) > 0).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    label = weights(r["covers"]).argmax(0).astype(np.uint8)
    line = cv2.morphologyEx(label, cv2.MORPH_GRADIENT, k) > 0
    for c in covers:
        line |= cv2.morphologyEx(c, cv2.MORPH_GRADIENT, k) > 0
    near = cv2.dilate(line.astype(np.uint8), np.ones((17, 17), np.uint8)) > 0
    ring = near & ~(cv2.dilate(line.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0)
    return float(grad[line & inside].mean() - grad[ring & inside].mean())


def main():
    EXP.mkdir(exist_ok=True)
    names, tune, test = list(sources()), (0, 1, 2), (10, 11, 12, 13)
    plan = [("E1 detector", d, replace(BEST, detector=d), .4) for d in ("sift", "orb")]
    plan += [("E2 ratio test", v, replace(BEST, ratio=v), .4) for v in (.5, .6, .7, .75, .8, .9, .99)]
    plan += [("E3 RANSAC threshold", v, replace(BEST, ransac=v), .4) for v in (.5, 1, 3, 5, 10, 25)]
    plan += [("E4 overlap, sift", v, BEST, v) for v in (.1, .2, .3, .4, .6)]
    plan += [("E4 overlap, orb", v, replace(BEST, detector="orb"), v) for v in (.1, .2, .3, .4, .6)]
    plan += [("E5 features", v, replace(BEST, features=v), .4) for v in (200, 500, 1000, 4000)]
    with Pool() as p:
        a = pd.DataFrame(p.map(alignment, [(*x, n, 100 * i + k) for x in plan for i, n in enumerate(names) for k in tune], chunksize=4))
        b = pd.DataFrame(p.map(alignment, [("test", d, replace(BEST, detector=d), .4, n, 100 * i + k) for d in ("sift", "orb")
                                           for i, n in enumerate(names) for k in test], chunksize=2))
    a.round(4).to_csv(EXP / "alignment_raw.csv", index=False)
    s = summary(a)
    s.to_csv(EXP / "alignment_summary.csv")
    print(s.to_string())
    b.round(4).to_csv(ROOT / "evaluation.csv", index=False)
    print(summary(b).to_string())

    rows, pairs = [], []
    for name in ("boat", "budapest"):
        photos = [cv2.imread(str(f)) for f in sorted((DATA / "opencv" / name).glob("*.jpg"))]
        for exposure in (False, True):
            for mode in ("none", "feather", "multiband"):
                r = stitch(photos, replace(BEST, blend=mode, exposure=exposure))
                rows.append(dict(series=name, exposure_correction=exposure, blending=mode, seam_visibility=seam_visibility(r, r["panorama"])))
        pairs += [dict(series=name, first=i + 1, second=j + 1, used=j in r["links"][i], matches=x["matches"], inliers=x["inliers"], inlier_ratio=x["ratio"], rmse_px=x["rmse"])
                  for (i, j), x in r["pairs"].items()]
        print(name, "photos used:", len(r["used"]), "projection:", r["projection"])
    rows = pd.DataFrame(rows).round(3)
    rows.to_csv(EXP / "blending.csv", index=False)
    print(rows.to_string())
    pairs = pd.DataFrame(pairs).round(3)
    pairs.to_csv(EXP / "real_pairs.csv", index=False)
    print(pairs[pairs.used].groupby("series")[["matches", "inlier_ratio", "rmse_px"]].mean())


if __name__ == "__main__":
    main()
