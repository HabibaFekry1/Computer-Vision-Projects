"""Find the court in one photo and warp it to a top-down view.

white-line mask -> HoughLinesP -> two line families -> matching with the court
template -> homography -> refinement -> top view
"""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import least_squares
from skimage.morphology import skeletonize

from court import B, L, X_LINES, Y_LINES, draw_court, outline_points, project

W = 1280                                    # photos are resized to this width


@dataclass
class Settings:
    """Tuned values. See the experiments in the README."""
    tophat: int = 13          # white lines must be thinner than this (pixels)
    white: int = 8            # how much brighter than the floor a line must be
    votes: int = 50           # HoughLinesP
    min_length: int = 45
    max_gap: int = 25
    refine: bool = True
    curves: bool = True       # also compare circles and three-point lines


def line_mask(img, s):
    """Thin bright structures: top-hat removes everything wider than a court line."""
    light = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0]
    light = cv2.GaussianBlur(light, (3, 3), 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s.tophat, s.tophat))
    m = (cv2.morphologyEx(light, cv2.MORPH_TOPHAT, k) > s.white).astype(np.uint8)
    n, lab, stat, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.maximum(stat[:, 2], stat[:, 3]) > 18                  # drop specks
    keep[0] = False
    return keep[lab].astype(np.uint8) * 255


def find_lines(mask, s, keep=(9, 9)):
    """Merge Hough segments into full lines (a, b, c) with a*x + b*y = c.

    Returns lines along the court (flat in the photo) and across it (steep).
    Assumes a photo from a long side of the court.
    """
    seg = cv2.HoughLinesP(mask, 1, np.pi / 360, s.votes, minLineLength=s.min_length, maxLineGap=s.max_gap)
    if seg is None:
        return [], [], []
    seg = np.asarray(seg).reshape(-1, 4).astype(float)
    length = np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1])
    groups = []
    for i in np.argsort(-length):
        x1, y1, x2, y2 = seg[i]
        p = np.array([[x1, y1], [x2, y2]])
        for g in groups:
            if abs(p @ g["n"] - g["c"]).max() < 5:
                g["pts"].append(p)
                g["len"] += length[i]
                break
        else:
            n = np.array([y1 - y2, x2 - x1]) / length[i]
            groups.append(dict(n=n, c=n @ p[0], pts=[p], len=length[i]))
    along, across = [], []
    for g in groups:
        pts = np.vstack(g["pts"])
        vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
        n = np.array([-vy, vx])
        # Count mask pixels under the line: overlapping segments are not counted twice.
        t = np.arange(((pts - (x0, y0)) @ (vx, vy)).min(), ((pts - (x0, y0)) @ (vx, vy)).max())
        px, py = np.rint(x0 + t * vx).astype(int), np.rint(y0 + t * vy).astype(int)
        ok = (px > 0) & (py > 0) & (px < mask.shape[1] - 1) & (py < mask.shape[0] - 1)
        weight = (cv2.dilate(mask, np.ones((3, 3), np.uint8))[py[ok], px[ok]] > 0).sum()
        angle = abs(np.degrees(np.arctan2(vy, vx)))
        (along if min(angle, 180 - angle) < 20 else across).append((*n, n @ (x0, y0), weight))
    pick = [sorted(f, key=lambda g: -g[3])[:k] for f, k in zip((along, across), keep)]
    return pick[0], pick[1], seg


def homographies(src, dst):
    """Homographies for many sets of 4 point pairs at once (N x 4 x 2)."""
    src, dst = src / 10, dst / 1000                         # similar magnitudes keep the system stable
    n = len(src)
    x, y, u, v = src[..., 0], src[..., 1], dst[..., 0], dst[..., 1]
    o, i = np.zeros_like(x), np.ones_like(x)
    A = np.concatenate([np.stack([x, y, i, o, o, o, -u * x, -u * y], -1), np.stack([o, o, o, x, y, i, -v * x, -v * y], -1)], 1)
    b = np.concatenate([u, v], 1)
    good = abs(np.linalg.det(A / np.abs(A).max(axis=2, keepdims=True))) > 1e-12
    H = np.full((n, 9), np.nan)
    H[good, :8] = np.linalg.solve(A[good], b[good][..., None])[..., 0]
    H[:, 8] = 1
    return np.diag([1000, 1000, 1.0]) @ H.reshape(n, 3, 3) @ np.diag([.1, .1, 1])


def score(Hs, pts, near, shape):
    """Share of the visible template points that lie on a white line, for many homographies."""
    p = np.c_[pts, np.ones(len(pts))]
    q = np.einsum("nij,kj->nki", Hs, p)
    with np.errstate(all="ignore"):
        x, y = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]
    h, w = shape
    vis = (q[..., 2] * q[:, :1, 2] > 0) & (x >= 0) & (y >= 0) & (x < w - 1) & (y < h - 1)
    xi, yi = np.where(vis, x, 0).astype(int), np.where(vis, y, 0).astype(int)
    hit = near[yi, xi] * vis
    share = vis.mean(axis=1)
    s = hit.sum(axis=1) / np.maximum(vis.sum(axis=1), 1)
    return np.where(share > .3, s * np.minimum(share / .55, 1) ** .5, 0)


def match_template(along, across, mask, s):
    """Try every assignment of 2 + 2 detected lines to court lines and keep the best.

    The order of the lines is preserved by the camera, which removes most
    assignments: the far sideline is above the near one, and so on.
    """
    if len(along) < 2 or len(across) < 2:
        return None, 0.0
    h, w = mask.shape
    along = sorted(along, key=lambda g: (g[2] - g[0] * w / 2) / g[1])          # top to bottom
    across = sorted(across, key=lambda g: (g[2] - g[1] * h * .5) / g[0])       # left to right
    A, C = np.array(along)[:, :3], np.array(across)[:, :3]
    det = A[:, None, 0] * C[None, :, 1] - A[:, None, 1] * C[None, :, 0]
    X = np.stack([(A[:, None, 2] * C[None, :, 1] - A[:, None, 1] * C[None, :, 2]) / det,
                  (A[:, None, 0] * C[None, :, 2] - A[:, None, 2] * C[None, :, 0]) / det], -1)
    src, dst = [], []
    for y1, y2 in combinations(Y_LINES, 2):
        for x1, x2 in combinations(X_LINES, 2):
            m = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            for i, j in combinations(range(len(A)), 2):
                for k, l in combinations(range(len(C)), 2):
                    src.append(m)
                    dst.append((X[i, k], X[i, l], X[j, l], X[j, k]))
    Hs = homographies(np.float64(src), np.float64(dst))
    # plausible camera: the near side is wider than the far side, and nothing is mirrored
    corner = np.einsum("nij,kj->nki", Hs, np.array([(0, 0, 1), (L, 0, 1), (L, B, 1), (0, B, 1.0)]))
    with np.errstate(all="ignore"):
        c = corner[..., :2] / corner[..., 2:]
        far, near_ = c[:, 1, 0] - c[:, 0, 0], c[:, 2, 0] - c[:, 3, 0]
        ok = np.isfinite(Hs).all((1, 2)) & (corner[..., 2] > 0).all(1) & (far > w * .25) & (near_ > far) & (near_ < 5 * w) & \
            (c[:, 3, 1] > c[:, 0, 1] + 30) & (c[:, 2, 1] > c[:, 1, 1] + 30)
    Hs = Hs[ok]
    if not len(Hs):
        return None, 0.0
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5)
    coarse, wide = outline_points(1.0, s.curves), np.exp(-(dist / 9) ** 2)       # tolerant first pass
    first = np.concatenate([score(Hs[i:i + 3000], coarse, wide, mask.shape) for i in range(0, len(Hs), 3000)])
    top = Hs[np.argsort(-first)[:80]]
    rated = sorted(((agreement(H, mask, dist, s), i) for i, H in enumerate(top)), reverse=True)
    if not s.refine:
        return top[rated[0][1]], rated[0][0]
    # Refine several candidates, because small line errors can hide the correct one.
    refined = [refine(top[i], mask, s) for _, i in rated[:15]]
    values = [agreement(H, mask, dist, s) for H in refined]
    return refined[int(np.argmax(values))], max(values)


def agreement(H, mask, dist, s):
    """Template points that lie on white lines x white lines explained by the template (0 to 1)."""
    fine = outline_points(.2, s.curves)
    a = score(H[None], fine, np.exp(-(dist / 4) ** 2), mask.shape)[0]
    q = project(H, fine)
    canvas = np.zeros_like(mask)
    for x, y in q[(abs(q) < 5000).all(1)].astype(int):
        cv2.circle(canvas, (int(x), int(y)), 6, 255, -1)
    return float(a * ((canvas > 0) & (mask > 0)).sum() / max((mask > 0).sum(), 1))


def refine(H, mask, s):
    """Move the four projected corner points until the template lies on the lines."""
    # Distance to the centre of the painted lines: with the full mask, every position
    # inside a thick line would look equally good.
    centre = skeletonize(mask > 0).astype(np.uint8) * 255
    dist = np.minimum(cv2.distanceTransform(255 - centre, cv2.DIST_L2, 5), 40)
    pts = outline_points(.25, s.curves)
    base = np.float32([(4, 1), (24, 1), (24, 14), (4, 14)])
    start = project(H, base).ravel()

    def residual(v):
        q = project(cv2.getPerspectiveTransform(base, np.float32(v).reshape(4, 2)), pts)
        inside = (q > 1).all(1) & (q[:, 0] < mask.shape[1] - 2) & (q[:, 1] < mask.shape[0] - 2)
        d = cv2.remap(dist, q[None, :, 0].astype(np.float32), q[None, :, 1].astype(np.float32), cv2.INTER_LINEAR)[0]
        return np.where(inside, d, 0)

    r = least_squares(residual, start, loss="soft_l1", f_scale=1.5, diff_step=1e-3, max_nfev=60)
    return cv2.getPerspectiveTransform(base, np.float32(r.x).reshape(4, 2))


def detect(photo, s=None):
    """Returns a dictionary; H maps metres on the court to pixels of the resized photo."""
    s = s or Settings()
    k = W / photo.shape[1]
    img = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k != 1 else photo
    mask = line_mask(img, s)
    along, across, seg = find_lines(mask, s)
    H, conf = match_template(along, across, mask, s)
    return dict(img=img, mask=mask, along=along, across=across, segments=seg, H=H, confidence=conf, scale=k)


def top_view(img, H, scale=40, margin=1.5):
    """Photo warped to the court plane."""
    M = np.array([[scale, 0, margin * scale], [0, scale, margin * scale], [0, 0, 1.0]])
    size = int((L + 2 * margin) * scale), int((B + 2 * margin) * scale)
    return cv2.warpPerspective(img, M @ np.linalg.inv(H), size, flags=cv2.INTER_LINEAR)


def tactical(H, points, scale=40):
    """Drawing of the court with image points (for example players' feet) placed on it."""
    img, M = draw_court(scale)
    metres = project(np.linalg.inv(H), points) if len(points) else np.empty((0, 2))
    for i, p in enumerate(project(M, metres) if len(points) else []):
        c = tuple(int(v) for v in p)
        cv2.circle(img, c, 14, (40, 40, 220), -1, cv2.LINE_AA)
        cv2.putText(img, str(i + 1), (c[0] - 7, c[1] + 7), 0, .6, (255, 255, 255), 2, cv2.LINE_AA)
    return img, metres


def overlay(r):
    out = r["img"].copy()
    if r["H"] is not None:
        for x, y in project(r["H"], outline_points(.1)):
            if 0 <= x < out.shape[1] and 0 <= y < out.shape[0]:
                cv2.circle(out, (int(x), int(y)), 2, (0, 0, 255), -1)
    return out
