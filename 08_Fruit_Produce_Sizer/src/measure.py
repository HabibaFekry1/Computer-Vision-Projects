"""Measure produce in photos.   python src/measure.py photo.jpg [more.jpg]"""
import sys
from pathlib import Path

import cv2

from calibrate import load_camera
from sizer import draw, measure

K, dist = load_camera()
for f in map(Path, sys.argv[1:]):
    items, d = measure(cv2.imread(str(f)), K, dist)
    if items is None:
        print(f"{f.name}: no reference card found")
        continue
    cv2.imwrite(f"{f.stem}_measured.jpg", draw(d, items))
    for i in items:
        print(f"{f.name}: {i['length']:.1f} x {i['width']:.1f} mm")
