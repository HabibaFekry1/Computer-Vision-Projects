"""Read the card fields with Tesseract and measure the character error rate."""
import json
import re

import cv2
import pytesseract

from make_dataset import FIELDS, ROOT

TRUTH = json.loads((ROOT / "dataset" / "text.json").read_text())


def read_fields(card):
    """Field positions are known because every card uses the same layout."""
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    out = {}
    for name, (x0, y0, x1, y1) in FIELDS.items():
        crop = cv2.resize(gray[y0 - 4:y1, x0 - 12:x1], None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        text = pytesseract.image_to_string(crop, config="--psm 7")
        out[name] = re.sub(r"[^A-Z0-9 -]", "", text.upper()).strip()
    return out


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def cer(found, truth):
    """Wrong, missing and extra characters / number of true characters."""
    return sum(edits(found[k], truth[k]) for k in truth) / sum(len(v) for v in truth.values())
