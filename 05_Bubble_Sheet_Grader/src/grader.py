"""Read a photographed answer sheet.

markers -> homography -> adaptive threshold -> bubble contours -> fill ratio -> answers
"""
from dataclasses import dataclass

import cv2
import numpy as np

from template import DIGITS, H, MARKERS, OPTIONS, QUESTIONS, R, W, answer_bubble, id_bubble


@dataclass
class Settings:
    """Tuned values. See the experiments in the README."""
    block: int = 101         # adaptive-threshold neighbourhood
    C: int = 55              # how much darker than the neighbourhood counts as ink
    fill: float = 0.45       # ink ratio needed for a filled bubble
    doubt: float = 0.15      # ratios this close to `fill` are sent to manual review
    inner: float = 0.75      # part of the bubble radius that is measured (skips the printed ring)


def find_markers(photo):
    """Centres of the four corner markers in the order TL, TR, BR, BL of the sheet."""
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    s = 1400 / max(gray.shape)
    g = cv2.GaussianBlur(cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (3, 3), 0)
    found = []
    for block in (61, 101, 161):
        m = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 12)
        contours, tree = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for i, c in enumerate(contours):
            area = cv2.contourArea(c)
            if tree[0][i][3] >= 0 or not 250 < area < 6000:
                continue
            poly = cv2.approxPolyDP(c, .08 * cv2.arcLength(c, True), True)
            (cx, cy), (a, b), _ = cv2.minAreaRect(c)
            if len(poly) != 4 or min(a, b) < .6 * max(a, b) or area < .82 * a * b:
                continue
            hole, k = 0, tree[0][i][2]
            while k >= 0:
                hole, k = max(hole, cv2.contourArea(contours[k])), tree[0][k][0]
            ring = cv2.boundingRect(c)
            x0, y0, x1, y1 = ring[0] - 8, ring[1] - 8, ring[0] + ring[2] + 8, ring[1] + ring[3] + 8
            around = g[max(y0, 0):y1, max(x0, 0):x1]
            if around.size and np.percentile(around, 90) - g[int(cy), int(cx)] * (hole == 0) < 25:
                continue
            found.append((cx, cy, area, .05 < hole / area < .4))
    best = None
    pts = []
    for f in found:                                        # merge results of the three thresholds
        if all(np.hypot(f[0] - p[0], f[1] - p[1]) > 10 for p in pts):
            pts.append(f)
    solid, holes = [p for p in pts if not p[3]], [p for p in pts if p[3]]
    want = np.linalg.norm(MARKERS[1] - MARKERS[0]) / np.linalg.norm(MARKERS[3] - MARKERS[0])
    for tl in holes:
        for i in range(len(solid)):
            for j in range(len(solid)):
                for k in range(len(solid)):
                    if len({i, j, k}) < 3:
                        continue
                    q = np.float32([tl[:2], solid[i][:2], solid[j][:2], solid[k][:2]])
                    d = np.roll(q, -1, 0) - q
                    n = np.roll(d, -1, 0)
                    turn = d[:, 0] * n[:, 1] - d[:, 1] * n[:, 0]
                    if (turn <= 0).any():                  # must run clockwise and be convex
                        continue
                    e = np.linalg.norm(d, axis=1)
                    ratio = (e[0] + e[2]) / (e[1] + e[3])
                    score = cv2.contourArea(q) * np.exp(-(np.log(ratio / want) / .25) ** 2)
                    if best is None or score > best[0]:
                        best = (score, q / s)
    return None if best is None else best[1]


def flatten(photo, markers):
    M = cv2.getPerspectiveTransform(markers, MARKERS)
    return cv2.warpPerspective(photo, M, (W, H), flags=cv2.INTER_AREA)


def ink_mask(sheet, s, C=None):
    g = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
    # Equalise the paper brightness first, so C means the same in light and in shadow.
    paper = cv2.medianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8)), 31)
    g = cv2.divide(g, np.maximum(paper, 10), scale=235)
    return cv2.adaptiveThreshold(cv2.GaussianBlur(g, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, s.block, s.C if C is None else C)


def find_bubbles(ink):
    """Round contours of bubble size."""
    out = []
    for c in cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if 1.5 * R < w < 2.8 * R and 1.5 * R < h < 2.8 * R and .7 < w / h < 1.4:
            out.append((x + w / 2, y + h / 2))
    return np.array(out).reshape(-1, 2)


def local_shift(bubbles, x, y):
    """Paper is never perfectly flat: move the expected position by the median offset
    of the bubble contours detected nearby."""
    if not len(bubbles):
        return x, y
    d = bubbles - (x, y)
    pitch = np.array([74, 46]) if y > 650 else np.array([58, 36])
    near = (abs(d) < pitch * 2.6).all(1)
    if near.sum() < 4:
        return x, y
    off = (d[near] + pitch / 2) % pitch - pitch / 2         # distance to the printed grid
    m = np.median(off, axis=0)
    return (x + m[0], y + m[1]) if np.hypot(*m) < 9 else (x, y)


def fill_ratio(ink, x, y, s):
    r = R * s.inner
    x0, y0 = int(round(x)), int(round(y))
    k = int(np.ceil(r))
    yy, xx = np.ogrid[-k:k + 1, -k:k + 1]
    patch = ink[y0 - k:y0 + k + 1, x0 - k:x0 + k + 1]
    return float((patch[(xx * xx + yy * yy) <= r * r] > 0).mean())


def decide(ratios, s, symbols):
    """One symbol, '-' for blank or '*' for several marks, plus a reason for manual review."""
    r = np.array(ratios)
    full = np.flatnonzero(r >= s.fill)
    unsure = (abs(r - s.fill) < s.doubt).any()
    if len(full) == 0:
        return "-", "faint mark" if unsure else "blank"
    if len(full) > 1:
        return "*", "several marks"
    return symbols[full[0]], "unclear mark" if unsure else ""


def read_sheet(photo, s=None):
    """Returns a dictionary with the student number, answers, fill ratios and review list, or None."""
    s = s or Settings()
    m = find_markers(photo)
    if m is None:
        return None
    sheet = flatten(photo, m)
    ink = ink_mask(sheet, s)
    bubbles = find_bubbles(ink_mask(sheet, s, C=18))        # sensitive enough for the thin gray rings
    pos = np.array([[local_shift(bubbles, *answer_bubble(q, o)) for o in range(len(OPTIONS))] for q in range(QUESTIONS)])
    ratios = np.array([[fill_ratio(ink, *p, s) for p in row] for row in pos])
    result = [decide(r, s, OPTIONS) for r in ratios]
    number = "".join(decide([fill_ratio(ink, *local_shift(bubbles, *id_bubble(d, v)), s) for v in range(10)], s, "0123456789")[0]
                     for d in range(DIGITS))
    return dict(student=number, answers="".join(a for a, _ in result), review={q + 1: why for q, (_, why) in enumerate(result) if why},
                ratios=ratios, positions=pos, sheet=sheet, ink=ink, bubbles=bubbles, markers=m)


def annotate(r, key):
    """Green: correct. Red: wrong (blue ring shows the right answer). Orange: review."""
    out = r["sheet"].copy()
    for q in range(QUESTIONS):
        for o, letter in enumerate(OPTIONS):
            p = tuple(int(v) for v in r["positions"][q][o])
            if r["answers"][q] == letter:
                cv2.circle(out, p, R + 5, (40, 180, 40) if letter == key[q] else (40, 40, 230), 4, cv2.LINE_AA)
            elif letter == key[q]:
                cv2.circle(out, p, R + 5, (230, 140, 30), 2, cv2.LINE_AA)
        if q + 1 in r["review"]:
            x, y = r["positions"][q][3]
            cv2.putText(out, "review", (int(x) + 28, int(y) + 7), 0, .6, (0, 120, 255), 2, cv2.LINE_AA)
    score = sum(a == k for a, k in zip(r["answers"], key))
    cv2.putText(out, f"No. {r['student']}   {score}/{QUESTIONS}", (150, 610), 0, 1.3, (0, 0, 200), 3, cv2.LINE_AA)
    return out
