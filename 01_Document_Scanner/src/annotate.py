"""Mark the four true page corners by clicking them.

    python src/annotate.py dataset/original

Click top-left, top-right, bottom-right, bottom-left.
Keys:  r = redo   Enter = save and go on   s = skip   Esc = quit
Rows are added to (or replaced in) dataset/ground_truth.csv.
"""
import csv
import sys
from pathlib import Path

import cv2

from make_variants import ROOT, read_truth

HEADER = "image,tl_x,tl_y,tr_x,tr_y,br_x,br_y,bl_x,bl_y".split(",")


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dataset" / "original"
    path = ROOT / "dataset" / "ground_truth.csv"
    truth = {k: v.ravel().tolist() for k, v in read_truth(path).items()} if path.exists() else {}
    for f in sorted(folder.glob("*.jpg")):
        img = cv2.imread(str(f))
        s = 900 / max(img.shape[:2])
        base = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        pts = []

        def click(event, x, y, *_):
            if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
                pts.append((x, y))

        cv2.namedWindow("corners")
        cv2.setMouseCallback("corners", click)
        while True:
            view = base.copy()
            for i, p in enumerate(pts):
                cv2.circle(view, p, 4, (0, 0, 255), -1)
                cv2.putText(view, "TL TR BR BL".split()[i], (p[0] + 6, p[1] + 14), 0, .5, (0, 0, 255), 1)
            cv2.imshow("corners", view)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("r"):
                pts.clear()
            elif key in (ord("s"), 27) or (key in (10, 13) and len(pts) == 4):
                break
        if key in (10, 13):
            truth[f.name] = [round(v / s, 1) for p in pts for v in p]
        if key == 27:
            break
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows([k, *v] for k, v in truth.items())
    print(f"Saved {len(truth)} rows to {path}")


if __name__ == "__main__":
    main()
