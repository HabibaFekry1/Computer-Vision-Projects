"""Stitch the photos in a folder, in any order.

    python src/make_panorama.py my_photos --out panorama.jpg
"""
import argparse
from pathlib import Path

import cv2

from stitcher import Settings, stitch

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", default="panorama.jpg")
    ap.add_argument("--projection", choices=["auto", "plane", "cylinder"], default="auto")
    ap.add_argument("--work", type=int, default=1200, help="long side used for each photo")
    a = ap.parse_args()
    files = sorted(f for f in a.folder.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    try:
        r = stitch([cv2.imread(str(f)) for f in files], Settings(projection=a.projection, work=a.work))
    except ValueError as e:
        raise SystemExit(str(e))
    cv2.imwrite(a.out, r["cropped"])
    print("Order:", ", ".join(files[i].name for i in r["order"]))
    if len(r["used"]) < len(files):
        print("Not used (no overlap found):", ", ".join(f.name for i, f in enumerate(files) if i not in r["used"]))
    print(f"Projection: {r['projection']}. Saved to {a.out}")
