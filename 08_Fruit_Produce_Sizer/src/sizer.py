"""Measure fruit and vegetables in millimetres from one photo.

undistort -> reference card -> table plane and camera position -> segmentation
-> outline -> size on the plane -> 3D correction
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

CARD_MM = (85.60, 53.98)


@dataclass
class Settings:
    """Tuned values. See the experiments in the README."""
    segment: str = "color_otsu"      # gray_otsu, color_otsu or grabcut
    light_weight: float = 0.6        # importance of brightness against colour (low = ignores shadows)
    blur: int = 3
    opening: int = 9                 # removes small specks and thin shadow edges
    size: str = "ellipsoid"          # plane, sphere or ellipsoid


def side_contrast(lab, q, offset=8):
    """Weakest of the four sides: how much brighter is the card than the table next to it?"""
    c = q.mean(0)
    worst = 40.0
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        t = np.linspace(.1, .9, 25)[:, None]
        p, n = a * (1 - t) + b * t, np.array([b[1] - a[1], a[0] - b[0]]) / (np.linalg.norm(b - a) + 1e-6)
        n = n if (a - c) @ n > 0 else -n
        i, o = (np.rint(p + k * n).astype(int) for k in (-offset, offset))
        h, w = lab.shape[:2]
        if o.min() < 0 or (o[:, 0] >= w).any() or (o[:, 1] >= h).any():
            return 0.0
        worst = min(worst, float(np.percentile(lab[i[:, 1], i[:, 0], 0] - lab[o[:, 1], o[:, 0], 0], 20)))
    return max(worst, 0) / 40


def find_card(img):
    """Four corners of the white reference card (the largest bright, colourless rectangle)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    best = None
    for w in (0.0, 1.0):                                    # with and without the colour penalty
        for level in (0, -1, *range(100, 250, 10)):         # Otsu, local, then a scan of fixed levels
            g = (lab[..., 0] - w * chroma).clip(0, 255).astype(np.uint8)
            if level > 0:                                   # needed for a white card on a light table
                m = cv2.threshold(g, level, 255, cv2.THRESH_BINARY)[1]
            elif level < 0:
                m = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 401, -15)
            else:
                m = cv2.threshold(g, 0, 255, cv2.THRESH_OTSU)[1]
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
            for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                c = cv2.convexHull(c)
                poly = cv2.approxPolyDP(c, .03 * cv2.arcLength(c, True), True)
                area = cv2.contourArea(c)
                if len(poly) != 4 or not .008 * m.size < area < .4 * m.size:
                    continue
                q = poly.reshape(4, 2).astype(np.float32)
                fill = area / max(cv2.contourArea(cv2.boxPoints(cv2.minAreaRect(c))), 1)
                (_, (a, b), _) = cv2.minAreaRect(c)
                ratio = max(a, b) / max(min(a, b), 1)
                score = fill ** 6 * np.exp(-((ratio - 1.586) / .25) ** 2) * side_contrast(lab, q)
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


def table_pose(card, K):
    """Position of the camera relative to the table, from the four card corners.

    Table coordinates are in mm, z = 0 on the table and negative towards the camera.
    """
    w, h = CARD_MM
    obj = np.float32([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]])
    _, rvec, t = cv2.solvePnP(obj, card, K, None, flags=cv2.SOLVEPNP_IPPE)
    R = cv2.Rodrigues(rvec)[0]
    return R, (-R.T @ t).ravel()


def segment(img, card, s):
    """Mask of everything that is neither table nor card."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (s.blur, s.blur), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    keep = np.ones(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(keep, np.int32(card.mean(0) + (card - card.mean(0)) * 1.12), 0)
    if s.segment == "gray_otsu":
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        t, m = cv2.threshold(g[keep > 0], 0, 255, cv2.THRESH_OTSU)
        mask = (g < t).astype(np.uint8)
        if mask[keep > 0].mean() > .5:                 # produce is the smaller class
            mask = 1 - mask
    else:
        # The table fills most of the picture, so its colour is the median colour.
        ref = np.median(lab[keep > 0], axis=0)
        diff = (lab - ref) * [s.light_weight, 1, 1]
        d = np.linalg.norm(diff, axis=2).clip(0, 255).astype(np.uint8)
        t = cv2.threshold(d[keep > 0], 0, 255, cv2.THRESH_OTSU)[0]
        mask = (d > t).astype(np.uint8)
    mask &= keep
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s.opening, s.opening))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    if s.segment == "grabcut":
        gc = np.where(cv2.dilate(mask, k, iterations=2) > 0, cv2.GC_PR_FGD, cv2.GC_BGD).astype(np.uint8)
        gc[cv2.erode(mask, k, iterations=2) > 0] = cv2.GC_FGD
        cv2.grabCut(img, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
        mask = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) & keep
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def fit_ellipsoid(rays, C, start):
    """Fit a lying ellipsoid whose surface just touches every outline ray.

    Scaled by its half-axes the ellipsoid is a unit sphere, so each tangent ray must
    pass its centre at distance 1. Unknowns: length, width (= height), x, y, angle.
    """
    def residual(p):
        L, W, x, y, a = p
        ca, sa = np.cos(a), np.sin(a)
        M = np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]]) / (np.array([L, W, W]) / 2)[:, None]
        o, d = M @ (C - [x, y, -W / 2]), rays @ M.T
        return np.linalg.norm(np.cross(o, d), axis=1) / np.linalg.norm(d, axis=1) - 1

    r = least_squares(residual, start, loss="soft_l1", f_scale=.02, x_scale=(10, 10, 10, 10, .2))
    return r.x, float(np.sqrt(np.mean(residual(r.x) ** 2)))


def ripeness(img, mask):
    """Colour stage of a tomato from its median hue (OpenCV hue: 0-179)."""
    hue = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 0][mask > 0].astype(int)
    h = np.median((hue + 90) % 180) - 90                 # red wraps around 0
    return "ripe" if h < 6 else "turning" if h < 25 else "green"


def measure(photo, K, dist, s=None):
    """Returns (list of items, details). The list is None when no card is found."""
    s = s or Settings()
    img = cv2.undistort(photo, K, dist) if dist is not None else photo
    card = find_card(img)
    if card is None:
        return None, dict(img=img)
    R, C = table_pose(card, K)
    mask = segment(img, card, s)
    items = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if cv2.contourArea(c) < .0008 * mask.size or x < 2 or y < 2 or x + w > mask.shape[1] - 2 or y + h > mask.shape[0] - 2:
            continue
        hull = cv2.convexHull(c).reshape(-1, 2).astype(np.float64)
        pts = c.reshape(-1, 2)[::max(len(c) // 200, 1)].astype(np.float64)

        def to_rays(p):
            return np.c_[(p[:, 0] - K[0, 2]) / K[0, 0], (p[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(p))] @ R

        r = to_rays(hull)
        plane = (C + r * (-C[2] / r[:, 2])[:, None])[:, :2]
        (cx, cy), (a, b), ang = cv2.minAreaRect(plane.astype(np.float32))
        ang = np.radians(ang) + (np.pi / 2 if b > a else 0)
        L, W, fit = max(a, b), min(a, b), 0.0
        if s.size != "plane":
            # The outline is the widest part, above the table and closer to the camera.
            Hc = -C[2]
            q = (W / 2) ** 2
            half = (-q + np.sqrt(q * q + q * Hc * Hc)) / Hc
            L, W = L * half / (W / 2), 2 * half
        if s.size == "ellipsoid":
            k = 1 - (W / 2) / Hc
            start = [L, W, C[0] + (cx - C[0]) * k, C[1] + (cy - C[1]) * k, ang]
            (L, W, *_), fit = fit_ellipsoid(to_rays(pts), C, start)
            L, W = max(L, W), min(L, W)
        m = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(m, [c], -1, 1, -1)
        mom = cv2.moments(c)
        items.append(dict(length=float(L), width=float(W), fit=fit, contour=c, x=mom["m10"] / mom["m00"], y=mom["m01"] / mom["m00"],
                          stage=ripeness(img, m)))
    return items, dict(img=img, card=card, mask=mask, height=-C[2])


def draw(d, items):
    out = d["img"].copy()
    cv2.polylines(out, [np.int32(d["card"])], True, (255, 140, 0), 3, cv2.LINE_AA)
    for i in items:
        cv2.drawContours(out, [i["contour"]], -1, (0, 220, 0), 3, cv2.LINE_AA)
        for k, t in enumerate((f"{i['length']:.1f} x", f"{i['width']:.1f} mm")):
            o = (int(i["x"]) - 58, int(i["y"]) + 26 * k)
            cv2.putText(out, t, o, 0, .75, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(out, t, o, 0, .75, (255, 255, 255), 2, cv2.LINE_AA)
    return out
