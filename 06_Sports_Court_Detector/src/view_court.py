"""Make a top view from a photo; optional player positions as pixel pairs.

    python src/view_court.py photo.jpg 640,410 820,395
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from detector import detect, overlay, tactical, top_view

img = cv2.imread(sys.argv[1])
r = detect(img)
if r["H"] is None:
    raise SystemExit("No court found.")
stem = Path(sys.argv[1]).stem
pts = [tuple(float(v) * r["scale"] for v in a.split(",")) for a in sys.argv[2:]]
drawing, metres = tactical(r["H"], np.float32(pts).reshape(-1, 2))
for name, i in (("overlay", overlay(r)), ("top", top_view(r["img"], r["H"])), ("tactical", drawing)):
    cv2.imwrite(f"{stem}_{name}.jpg", i)
print(f"Confidence {r['confidence']:.2f}{'  CHECK THE OVERLAY' if r['confidence'] < .4 else ''}")
for i, (x, y) in enumerate(metres):
    print(f"Player {i + 1}: {x:.1f} m along, {y:.1f} m across")
