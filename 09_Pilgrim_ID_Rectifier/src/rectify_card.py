"""Correct one photo or a folder.

    python src/rectify_card.py dataset/photos --out results
"""
import argparse
from pathlib import Path

import cv2

from enhance import process

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--other-card", action="store_true", help="the card does not use this project's layout")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    files = [a.input] if a.input.is_file() else sorted(p for p in a.input.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg"))
    for f in files:
        det, _, out = process(cv2.imread(str(f)), card=not a.other_card)
        if out is None:
            print(f"FAILED {f.name}: no card found")
            continue
        cv2.imwrite(str(a.out / f"{f.stem}_corrected.jpg"), out)
        print(f"{'CHECK' if det.warnings else 'OK':6}{f.name}: confidence {det.confidence:.2f}")
