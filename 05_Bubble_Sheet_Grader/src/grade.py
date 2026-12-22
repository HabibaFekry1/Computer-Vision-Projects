"""Grade a folder of photographed sheets.

    python src/grade.py dataset/photos dataset/answer_key.txt --out results

Writes scores.csv, item_analysis.csv, review.csv and one marked image per sheet.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from grader import annotate, read_sheet
from template import OPTIONS, QUESTIONS


def item_analysis(sheets, key):
    """Facility: share of students who answered correctly (0 = too hard, 1 = too easy).
    Discrimination: facility in the best third minus the worst third of the class.
    Around zero or negative means that the question or the key should be checked."""
    right = np.array([[a == k for a, k in zip(s["answers"], key)] for s in sheets])
    order, n = np.argsort(-right.sum(1), kind="stable"), max(len(sheets) // 3, 1)
    rows = []
    for q in range(QUESTIONS):
        chosen = [s["answers"][q] for s in sheets]
        f, d = right[:, q].mean(), right[order[:n], q].mean() - right[order[-n:], q].mean()
        rows.append(dict(question=q + 1, key=key[q], facility=round(f, 3), discrimination=round(d, 3),
                         **{o: chosen.count(o) for o in OPTIONS}, blank=chosen.count("-"), several=chosen.count("*"),
                         note="check question or key" if d <= 0 or f < .2 else "very easy" if f > .95 else ""))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", type=Path)
    ap.add_argument("key", type=Path, help=f"text file with {QUESTIONS} letters")
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    key = "".join(a.key.read_text().upper().split())
    if len(key) != QUESTIONS or set(key) - set(OPTIONS):
        raise SystemExit(f"The key must have {QUESTIONS} letters from {OPTIONS}.")
    a.out.mkdir(parents=True, exist_ok=True)
    sheets, scores, review = [], [], []
    for f in sorted(p for p in a.photos.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        r = read_sheet(cv2.imread(str(f)))
        if r is None:
            review.append(dict(file=f.name, student="", question="", reason="corner markers not found"))
            continue
        sheets.append(r)
        scores.append(dict(file=f.name, student=r["student"], score=sum(x == k for x, k in zip(r["answers"], key)),
                           out_of=QUESTIONS, to_review=len(r["review"]), answers=r["answers"]))
        review += [dict(file=f.name, student=r["student"], question=q, reason=w) for q, w in r["review"].items()]
        cv2.imwrite(str(a.out / f"{f.stem}_marked.jpg"), annotate(r, key), [1, 75])
    pd.DataFrame(scores).to_csv(a.out / "scores.csv", index=False)
    pd.DataFrame(review).to_csv(a.out / "review.csv", index=False)
    items = item_analysis(sheets, key)
    items.to_csv(a.out / "item_analysis.csv", index=False)
    s = pd.DataFrame(scores).score
    print(f"{len(sheets)} sheets graded. Mean {s.mean():.1f}, lowest {s.min()}, highest {s.max()} of {QUESTIONS}.")
    print(f"{len(review)} answers to review. Questions to check: {', '.join(items[items.note == 'check question or key'].question.astype(str)) or 'none'}")


if __name__ == "__main__":
    main()
