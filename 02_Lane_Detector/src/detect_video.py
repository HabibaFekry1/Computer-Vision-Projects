"""Draw the detected lane on a video.

    python src/detect_video.py dataset/videos/challenge.mp4 --out results/challenge.mp4
"""
import argparse
from pathlib import Path

import cv2

from lanes import H, W, LaneTracker, draw

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, default=Path("lanes.mp4"))
    ap.add_argument("--warn", type=float, default=0.4, help="lane-departure limit in metres")
    a = ap.parse_args()
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {a.video}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 25, (W, H))
    tracker, n, complete, alarms = LaneTracker(), 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = tracker.update(frame)
        n += 1
        complete += r["offset"] is not None
        alarms += r["offset"] is not None and abs(r["offset"]) > a.warn
        out.write(draw(r, a.warn))
    out.release()
    print(f"{n} frames, lane complete in {complete}, departure warning in {alarms}. Saved to {a.out}")
