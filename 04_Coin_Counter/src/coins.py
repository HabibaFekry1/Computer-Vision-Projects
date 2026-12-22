"""Count and classify Egyptian coins in one photo.

Gaussian blur -> reference card -> overhead view in millimetres -> HoughCircles
-> diameter refinement -> denomination -> total value
"""
from dataclasses import dataclass

import cv2
import numpy as np

CARD_MM = (85.60, 53.98)                                    # ID-1: any bank or ID card
DIAMETER = {"25pt": 21.0, "50pt": 23.0, "1EGP": 25.0}       # millimetres
VALUE = {"25pt": 0.25, "50pt": 0.50, "1EGP": 1.00}          # Egyptian pounds
# Expected colour strength (centre, ring): brass is yellow, steel is colourless
CHROMA = {"25pt": (4, 4), "50pt": (38, 38), "1EGP": (38, 4)}


@dataclass
class Settings:
    """Tuned values. See the experiments in the README."""
    blur: int = 7
    param1: int = 120            # upper Canny threshold inside HoughCircles
    param2: float = 30           # votes needed: lower finds more circles, also false ones
    min_dist: float = 0.85       # closest allowed centres, relative to the smallest coin
    scale: float = 6.0           # pixels per mm in the overhead view
    refine: bool = True          # measure the diameter again from the coin border
    size_error: float = 0.0      # simulated calibration error, for experiment E6 only
    color: bool = True           # use metal colour as a second clue


def find_card(img):
    """Four corners of the white reference card (the largest bright, colourless rectangle)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    best = None
    for w in (0.0, 1.0):                                    # with and without the colour penalty
        for block in (0, 401):                              # global, then local for uneven light
            g = (lab[..., 0] - w * chroma).clip(0, 255).astype(np.uint8)
            if block:
                m = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, -15)
            else:
                m = cv2.threshold(g, 0, 255, cv2.THRESH_OTSU)[1]
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
            for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                c = cv2.convexHull(c)
                poly = cv2.approxPolyDP(c, .03 * cv2.arcLength(c, True), True)
                area = cv2.contourArea(c)
                if len(poly) != 4 or not .02 * m.size < area < .4 * m.size:
                    continue
                q = poly.reshape(4, 2).astype(np.float32)
                fill = area / max(cv2.contourArea(cv2.boxPoints(cv2.minAreaRect(c))), 1)
                (_, (a, b), _) = cv2.minAreaRect(c)
                ratio = max(a, b) / max(min(a, b), 1)
                score = area * fill * np.exp(-((ratio - 1.586) / .35) ** 2)
                if best is None or score > best[0]:
                    best = (score, q)
    if best is None:
        return None
    q = best[1]
    d = q - q.mean(0)
    q = q[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]
    if np.linalg.norm(q[0] - q[1]) < np.linalg.norm(q[1] - q[2]):
        q = np.roll(q, 1, axis=0)                           # first side = long side
    if q[0, 0] > q[2, 0]:
        q = np.roll(q, 2, axis=0)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cornerSubPix(gray, q.reshape(-1, 1, 2).copy(), (7, 7), (-1, -1), (3, 40, .01)).reshape(4, 2)


def overhead(img, card, scale):
    """Homography from the card to millimetres, so a tilted photo becomes a top view."""
    w, h = CARD_MM
    H = cv2.getPerspectiveTransform(card, np.float32([[0, 0], [w, 0], [w, h], [0, h]]) * scale)
    ih, iw = img.shape[:2]
    frame = cv2.perspectiveTransform(np.float32([[[0, 0], [iw, 0], [iw, ih], [0, ih]]]), H)[0]
    lo, hi = frame.min(0), frame.max(0)
    size = np.minimum(hi - lo, 4000).astype(int)
    H = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]]) @ H
    return cv2.warpPerspective(img, H, tuple(int(v) for v in size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE), H


def refine_circle(gray, x, y, r, scale, reach):
    """Place 72 rays from the centre, find the outer border on each near the Hough
    radius, and fit a circle to those points (least squares, two rounds)."""
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    rad = np.arange(r - reach * scale, r + reach * scale, .5)
    px = (x + np.outer(rad, np.cos(a))).astype(np.float32)
    py = (y + np.outer(rad, np.sin(a))).astype(np.float32)
    prof = cv2.GaussianBlur(cv2.remap(gray, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32), (1, 5), 0)
    edge = -np.gradient(prof, axis=0)                       # coin is brighter than its surroundings
    # The rim gives strong edges too. The border is the OUTERMOST strong edge.
    strong = edge > .5 * edge.max(0)
    k = len(rad) - 1 - strong[::-1].argmax(0)
    k = np.array([max(i - 3, 0) + edge[max(i - 3, 0):i + 1, j].argmax() for j, i in enumerate(k)])
    pts = np.stack([px[k, range(72)], py[k, range(72)]], 1)
    keep = np.ones(72, bool)
    for _ in range(3):
        A = np.c_[2 * pts[keep], np.ones(keep.sum())]
        sol = np.linalg.lstsq(A, (pts[keep] ** 2).sum(1), rcond=None)[0]
        cx, cy = sol[:2]
        R = np.sqrt(max(sol[2] + cx * cx + cy * cy, 1))
        err = abs(np.hypot(*(pts - (cx, cy)).T) - R)
        keep = err <= max(np.median(err) * 2, .5)
    return (cx, cy, R) if abs(R - r) < 2 * scale else (x, y, r)


def metal(view, white, x, y, r):
    """Colour strength of the coin centre and of its ring, corrected with the white card."""
    yy, xx = np.ogrid[:view.shape[0], :view.shape[1]]
    x0, x1, y0, y1 = int(max(x - r, 0)), int(x + r) + 1, int(max(y - r, 0)), int(y + r) + 1
    patch = view[y0:y1, x0:x1].astype(np.float32) * white
    d = np.hypot(xx[:, x0:x1] - x, yy[y0:y1] - y)[:patch.shape[0], :patch.shape[1]] / r
    out = []
    for mask in (d < .55, (d > .74) & (d < .88)):
        c = np.median(patch[mask], axis=0)
        lab = cv2.cvtColor(np.float32([[c / max(c.max(), 1)]]) * .8, cv2.COLOR_BGR2LAB)[0, 0]
        out.append(float(np.hypot(lab[1], lab[2])))
    return out


def classify(d_mm, chroma, use_color):
    """Smallest cost wins. Confidence compares the best with the second-best coin."""
    cost = {}
    for k in DIAMETER:
        cost[k] = ((d_mm - DIAMETER[k]) / .6) ** 2
        if use_color:
            cost[k] += sum(((c - e) / 12) ** 2 for c, e in zip(chroma, CHROMA[k]))
    ranked = sorted(cost, key=cost.get)
    p = np.exp(-np.minimum([cost[k] for k in ranked], 1400) / 2 + cost[ranked[0]] / 2)
    return ranked[0], float(p[0] / p.sum())


def count_coins(img, s=None):
    """Returns (list of coins, total value, details) or (None, 0, details) without a card."""
    s = s or Settings()
    card = find_card(img)
    if card is None:
        return None, 0.0, {}
    view, H = overhead(img, card, s.scale)
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    small, large = min(DIAMETER.values()) / 2 * s.scale, max(DIAMETER.values()) / 2 * s.scale
    found = cv2.HoughCircles(cv2.GaussianBlur(gray, (s.blur, s.blur), 0), cv2.HOUGH_GRADIENT, 1.2,
                             s.min_dist * 2 * small, param1=s.param1, param2=s.param2,
                             minRadius=int(small * .9), maxRadius=int(large * 1.1))
    box = cv2.perspectiveTransform(card[None], H)[0]
    mask = cv2.fillConvexPoly(np.zeros(gray.shape, np.uint8), np.int32(box), 1)
    mask = cv2.erode(mask, np.ones((15, 15), np.uint8)) > 0
    white = np.median(view[mask], axis=0)
    white = white.max() / np.maximum(white, 1)
    back, coins = np.linalg.inv(H), []
    for x, y, r in ([] if found is None else np.asarray(found).reshape(-1, found.shape[-1])[:, :3]):
        if cv2.pointPolygonTest(box, (float(x), float(y)), True) > -.6 * r:
            continue                                        # on the card
        if s.refine:
            for reach in (2.5, 1.5, 1.0):                   # the Hough centre can be 1-2 mm off
                x, y, r = refine_circle(gray, x, y, r, s.scale, reach)
        d, c = 2 * r / s.scale * (1 + s.size_error), metal(view, white, x, y, r)
        kind, conf = classify(d, c, s.color)
        u, v = cv2.perspectiveTransform(np.float32([[[x, y]]]), back)[0, 0]
        coins.append(dict(coin=kind, diameter=d, confidence=conf, chroma=c, x=float(u), y=float(v), view=(x, y, r)))
    return coins, sum(VALUE[c["coin"]] for c in coins), dict(card=card, view=view, gray=gray)


def draw(view, coins):
    out = view.copy()
    colors = {"25pt": (255, 160, 60), "50pt": (60, 200, 60), "1EGP": (60, 60, 235)}
    for c in coins:
        x, y, r = (int(round(v)) for v in c["view"])
        cv2.circle(out, (x, y), r, colors[c["coin"]], 4, cv2.LINE_AA)
        text = c["coin"] + ("?" if c["confidence"] < .9 else "")
        cv2.putText(out, text, (x - 42, y + 10), 0, .9, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(out, text, (x - 42, y + 10), 0, .9, (255, 255, 255), 2, cv2.LINE_AA)
    return out
