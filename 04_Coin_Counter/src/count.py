"""Count the coins in one or more photos.   python src/count.py photo.jpg [more.jpg]"""
import sys
from collections import Counter
from pathlib import Path

import cv2

from coins import count_coins, draw

for f in map(Path, sys.argv[1:]):
    coins, total, d = count_coins(cv2.imread(str(f)))
    if coins is None:
        print(f"{f.name}: no reference card found")
        continue
    cv2.imwrite(f"{f.stem}_counted.jpg", draw(d["view"], coins))
    print(f"{f.name}: {len(coins)} coins, {total:.2f} EGP, {dict(Counter(c['coin'] for c in coins))}")
