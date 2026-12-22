"""Tune on the first half of each clip, test on the second half.

    python src/experiments.py

The lane position is compared with hand-read positions at two image rows
(y = 390 and y = 490 of 540) in 30 frames.
"""
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from lanes import Settings, LaneTracker

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
TRUTH = pd.read_csv(ROOT / "dataset" / "ground_truth.csv")
VIDEOS = list(TRUTH.video.unique())
BEST = Settings()
LIMIT = 20                    # pixels; about 13 cm on the road at the lower row


def night(frame, rng):
    """Simulated night: 18 % light plus sensor noise."""
    return (frame * .18 + rng.normal(0, 4, frame.shape)).clip(0, 255).astype(np.uint8)


def run(job):
    name, value, s, video, split, dark = job
    t = TRUTH[(TRUTH.video == video) & TRUTH.split.isin(split)].set_index("frame")
    cap, tracker, rng = cv2.VideoCapture(str(ROOT / "dataset" / "videos" / f"{video}.mp4")), LaneTracker(s), np.random.default_rng(2)
    errors, wrong, missed, n, i, last, jumps, both, ms = [], 0, 0, 0, -1, None, [], 0, []
    lo, hi = (0, t.index.max()) if "tune" in split else (t.index.min() - 25, t.index.max())
    while True:
        ok, f = cap.read()
        i += 1
        if not ok or i > hi:
            break
        if i < lo:
            continue
        f = cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA)
        if dark:
            f = night(f, rng)
        c = cv2.getTickCount()
        r = tracker.update(f)
        ms.append((cv2.getTickCount() - c) / cv2.getTickFrequency() * 1000)
        pos = [np.nan if r[k] is None else np.polyval(r[k], 490) for k in ("left", "right")]
        both += not np.isnan(pos).any()
        if last is not None:
            jumps += [abs(a - b) for a, b in zip(pos, last) if not np.isnan(a - b)]
        last = pos
        if i in t.index:
            for side in ("left", "right"):
                for row in (490, 390):
                    true = t.loc[i, f"{side}_{row}"]
                    if np.isnan(true):
                        continue
                    n += 1
                    if r[side] is None:
                        missed += 1
                        continue
                    e = abs(np.polyval(r[side], row) - true)
                    errors.append(e)
                    wrong += e > LIMIT
    frames = len(ms)
    return dict(experiment=name, value=str(value), video=video, points=n, correct=len(errors) - wrong, wrong=wrong, missed=missed,
                error_sum=sum(errors), errors=len(errors), frames=frames, both=both, jump_sum=sum(jumps), jumps=len(jumps), ms=np.median(ms))


def summary(df, by):
    g = df.groupby(by, sort=False)[["points", "correct", "wrong", "missed", "error_sum", "errors", "frames", "both", "jump_sum", "jumps"]].sum()
    out = pd.DataFrame(dict(recall=g.correct / g.points, precision=g.correct / (g.correct + g.wrong).clip(lower=1), mean_error_px=g.error_sum / g.errors.clip(lower=1),
                            frames_with_both_lines=g.both / g.frames, jitter_px=g.jump_sum / g.jumps.clip(lower=1)))
    return out.assign(ms_per_frame=df.groupby(by, sort=False).ms.median()).round(3)


def main():
    EXP.mkdir(exist_ok=True)
    plan = [("E0 input", "gray", replace(BEST, paint=False)), ("E0 input", "paint", BEST)]
    plan += [("E1 Canny", f"{a}/{b}", replace(BEST, canny_low=a, canny_high=b)) for a, b in ((20, 60), (30, 90), (50, 150), (100, 200), (150, 300))]
    plan += [("E2 Gaussian kernel", v, replace(BEST, blur=v)) for v in (3, 5, 9, 15)]
    plan += [("E3 top of the trapezoid", v, replace(BEST, roi_top=v)) for v in (.55, .58, .61, .65, .70)]
    plan += [("E4 Hough votes", v, replace(BEST, votes=v)) for v in (10, 20, 40, 60, 90)]
    plan += [("E5 maximum gap", v, replace(BEST, max_gap=v)) for v in (5, 20, 40, 80, 150)]
    plan += [("E6 smoothing alpha", v, replace(BEST, alpha=v)) for v in (.05, .1, .25, .5, 1.0)]
    plan += [("E7 hold frames", v, replace(BEST, hold=v)) for v in (0, 5, 12, 25)]
    base = replace(BEST, paint=False, canny_low=50, canny_high=150, alpha=1.0, hold=0)
    tests = [("A gray Canny, no smoothing", base, False), ("B gray Canny + smoothing", replace(BEST, paint=False), False),
             ("C paint channel + smoothing", BEST, False), ("D gray Canny + smoothing, night", replace(BEST, paint=False), True),
             ("E paint channel + smoothing, night", BEST, True)]
    with Pool() as p:
        a = pd.DataFrame(p.map(run, [(n, v, s, vid, ("tune",), False) for n, v, s in plan for vid in VIDEOS], chunksize=1))
        b = pd.DataFrame(p.map(run, [("test", n, s, vid, ("test",), d) for n, s, d in tests for vid in VIDEOS], chunksize=1))
    a.round(3).to_csv(EXP / "tuning_raw.csv", index=False)
    s = summary(a, ["experiment", "value"])
    s.to_csv(EXP / "tuning_summary.csv")
    print(s.to_string())
    s = summary(b, ["value"])
    s.to_csv(EXP / "test_summary.csv")
    print(s.to_string())
    s = summary(b, ["value", "video"])
    s.reset_index().rename(columns={"value": "system"}).to_csv(ROOT / "evaluation.csv", index=False)
    print(s.to_string())


if __name__ == "__main__":
    main()
