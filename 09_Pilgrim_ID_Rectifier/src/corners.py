"""Page and card corner detection, reused from Project 01 (01_Document_Scanner/src/scanner.py).

Canny + contours, with Hough-line intersection when the outline is broken, then a
homography computed with the Direct Linear Transform.

Added for cards (see fit_card): the white area below the coloured header is a
perfect rectangle and is easily mistaken for the whole card. The card layout is
known, so the missing header can be calculated from the white area.
"""
from dataclasses import dataclass, asdict
from itertools import combinations

import cv2
import numpy as np


FRAME = 14    # distance (px, padded working image) treated as "on the photo frame"
FRAME_SUPPORT = 0.2


@dataclass
class Config:
    """Every tunable value in one place. Defaults are the tuned configuration."""
    work_size: int = 1000      # long side, in pixels, of the image used for detection
    blur: int = 7              # Gaussian kernel size (odd)
    canny_low: int = 20
    canny_high: int = 60
    epsilon: float = 0.02      # approxPolyDP tolerance, fraction of the perimeter
    min_area: float = 0.10     # smallest accepted page, fraction of the image
    block_size: int = 51       # adaptive-threshold neighbourhood (odd)
    C: int = 10                # constant subtracted from the neighbourhood mean
    close: int = 5             # closing kernel that joins small gaps in the edges
    pad: int = 10              # border added so edges near the photo frame survive
    method: str = "auto"       # "contour", "hough" or "auto"
    card: bool = True          # use the known card layout
    accept: float = 0.60       # below this confidence the user is asked to check

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- geometry
def order_corners(pts):
    """Return the points as top-left, top-right, bottom-right, bottom-left.

    Sorting by angle around the centre is safe for strongly rotated pages,
    unlike the common x+y / x-y trick, which can pick one point twice.
    """
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    d = pts - pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]   # clockwise on screen
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def homography(src, dst):
    """3x3 homography from 4 point pairs using the Direct Linear Transform.

    Each pair (x, y) -> (u, v) gives two rows of A h = 0. The solution is the
    right singular vector of A with the smallest singular value.
    Points are normalised first (Hartley) so the system is well conditioned.
    """
    def normalise(p):
        c = p.mean(axis=0)
        s = np.sqrt(2) / np.linalg.norm(p - c, axis=1).mean()
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        return (p - c) * s, T

    s, Ts = normalise(np.asarray(src, np.float64))
    d, Td = normalise(np.asarray(dst, np.float64))
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    H = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


def rectify(image, corners):
    """Warp the page inside `corners` to an upright rectangle."""
    tl, tr, br, bl = corners = order_corners(corners)
    w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    w, h = max(w, 2), max(h, 2)
    target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    H = homography(corners, target)
    return cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_AREA), H


# ---------------------------------------------------------------- detection
def edge_map(image, cfg):
    """Grayscale, pad, blur and Canny. Returns blurred, edges, lab, scale.

    The padding repeats the border pixels. A constant border would draw a false
    edge around the whole photo, which is then detected as the "page".
    `lab` is a smoothed colour copy used to compare the two sides of a line.
    """
    scale = min(1.0, cfg.work_size / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    p = cfg.pad
    padded = cv2.copyMakeBorder(gray, p, p, p, p, cv2.BORDER_REPLICATE)
    blurred = cv2.GaussianBlur(padded, (cfg.blur, cfg.blur), 0)
    edges = cv2.Canny(blurred, cfg.canny_low, cfg.canny_high)
    lab = cv2.cvtColor(cv2.copyMakeBorder(small, p, p, p, p, cv2.BORDER_REPLICATE),
                       cv2.COLOR_BGR2LAB)
    return blurred, edges, cv2.blur(lab, (9, 9)).astype(np.float32), scale


def border_hits(starts, ends, edges, lab, samples=60, offset=10, contrast=12):
    """Sample points along segments and test each one for a real page border.

    A point counts when it lies on a Canny edge AND the colour differs between
    the two sides of the segment. The second test rejects ruled lines and text,
    which have the same paper on both sides. Shape (..., 2) -> (..., samples).
    """
    near = cv2.dilate(edges, np.ones((9, 9), np.uint8)) > 0
    h, w = near.shape
    a, b = np.asarray(starts, np.float32), np.asarray(ends, np.float32)
    t = np.linspace(0.03, 0.97, samples, dtype=np.float32)[:, None]
    pts = a[..., None, :] * (1 - t) + b[..., None, :] * t
    d = b - a
    normal = np.stack([-d[..., 1], d[..., 0]], -1) / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-6)
    normal = normal[..., None, :] * offset

    def at(img, p):
        x = np.rint(p[..., 0]).astype(int).clip(0, w - 1)
        y = np.rint(p[..., 1]).astype(int).clip(0, h - 1)
        return img[y, x]

    differs = np.linalg.norm(at(lab, pts + normal) - at(lab, pts - normal), axis=-1) > contrast
    frame = ((pts < FRAME) | (pts > np.array([w, h]) - FRAME)).any(axis=-1)
    return at(near, pts) & differs & ~frame, frame


def edge_support(quads, edges, lab):
    """How well each side of each quad matches a page border, 0 to 1 (N x 4).

    Points on the photo frame score only FRAME_SUPPORT: the page may continue
    beyond the picture, so there is almost no evidence of a border there.
    """
    q = np.asarray(quads, np.float32).reshape(-1, 4, 2)
    hit, frame = border_hits(q, np.roll(q, -1, axis=1), edges, lab)
    return np.where(frame, FRAME_SUPPORT, hit).mean(axis=2)


def angle_quality(quads):
    """1 when all corners are 90 degrees, 0 when one is 45 degrees or more off."""
    q = np.asarray(quads, np.float32).reshape(-1, 4, 2)
    a, b = np.roll(q, 1, axis=1) - q, np.roll(q, -1, axis=1) - q
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-6)
    worst = np.degrees(np.abs(np.arccos(cos.clip(-1, 1)) - np.pi / 2)).max(axis=1)
    return (1 - worst / 45).clip(0, 1)


def confidence(quads, edges, lab):
    """Average edge support, limited by the weakest side and by the corner angles."""
    s = edge_support(quads, edges, lab)
    return (0.5 * s.mean(axis=1) + 0.5 * s.min(axis=1)) * np.sqrt(angle_quality(quads))


CARD_RATIO = 1000 / 630           # width / height of the whole card (ID-1)
BODY_RATIO = 1000 / 520           # width / height of the white area only
HEADER = 110 / 520                # header height relative to the white area


def shape_score(quads, ratios, spread=0.12):
    """1 when width / height matches one of `ratios`, falling smoothly otherwise."""
    q = np.asarray(quads, np.float32).reshape(-1, 4, 2)
    if not ratios:
        return np.ones(len(q))
    side = np.linalg.norm(np.roll(q, -1, axis=1) - q, axis=2)
    ratio = np.log((side[:, 0] + side[:, 2] + 1e-6) / (side[:, 1] + side[:, 3] + 1e-6))
    off = np.min([abs(ratio - np.log(r)) for r in ratios], axis=0)
    return np.exp(-off ** 2 / (2 * spread ** 2))


def fit_card(quads, edges, lab):
    """Best whole-card outline for a list of candidate rectangles.

    Each candidate may be the whole card or only its white area. The coloured header
    can match the background, but the white area always stands out. So each
    explanation is scored by the edge evidence around its white area only, and the
    whole card is then calculated from the known layout.
    """
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    h = 110 / 630
    cards, bodies, prior = [], [], []
    for q in quads:
        H = homography(unit, q)

        def at(*pts):
            return cv2.perspectiveTransform(np.float32([pts]), H)[0]

        cards += [q, np.vstack([at((0, -HEADER), (1, -HEADER)), q[2:]])]
        bodies += [np.vstack([at((0, h), (1, h)), q[2:]]), q]
        prior += [shape_score(q, (CARD_RATIO,))[0], shape_score(q, (BODY_RATIO,))[0]]
    bodies = np.float32(bodies)
    support = edge_support(bodies, edges, lab)
    total = support.mean(axis=1) * np.sqrt(np.array(prior) * quad_area(bodies) / edges.size)
    i = int(total.argmax())
    return np.float32(cards[i]), float(confidence(bodies[i], edges, lab)[0])


def selection_score(quads, edges, lab, ratios=()):
    """Ranks candidates: average side support x corner angles x sqrt(area).

    The area term prefers the page over smaller rectangles printed on it. The
    weakest side is not used here (a cut-off page has one side without evidence),
    but it does lower `confidence`, so such a page is reported to the user.
    """
    mean = edge_support(quads, edges, lab).mean(axis=1)
    return mean * np.sqrt(angle_quality(quads) * quad_area(quads) / edges.size) * shape_score(quads, ratios)


def quad_area(quads):
    q = np.asarray(quads, np.float32).reshape(-1, 4, 2)
    x, y = q[..., 0], q[..., 1]
    return 0.5 * np.abs((x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1)).sum(axis=1))


def detect_contour(edges, cfg):
    """Required method: largest contour that simplifies to four corners."""
    k = np.ones((cfg.close, cfg.close), np.uint8)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    limit = cfg.min_area * edges.size
    for c in sorted((cv2.convexHull(c) for c in contours), key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < limit:
            break
        poly = cv2.approxPolyDP(c, cfg.epsilon * cv2.arcLength(c, True), True)
        if len(poly) == 4:
            return order_corners(poly)
    return None


def detect_regions(lab, cfg):
    """Rectangles from Otsu segmentation: the white paper is bright and colourless."""
    L, a, b = (lab[..., i] for i in range(3))
    chroma = np.hypot(a - 128, b - 128)
    found = []
    for channel, flag in ((L, cv2.THRESH_BINARY), (L - chroma, cv2.THRESH_BINARY)):
        ch = cv2.normalize(channel, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        mask = cv2.threshold(ch, 0, 255, flag + cv2.THRESH_OTSU)[1]
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            c = cv2.convexHull(c)
            if cv2.contourArea(c) > cfg.min_area * mask.size:
                poly = cv2.approxPolyDP(c, 0.03 * cv2.arcLength(c, True), True)
                if len(poly) == 4:
                    found.append(order_corners(poly))
    return found


def hough_lines(edges, lab, keep=14):
    """Distinct lines that look like page borders, as (horizontal, vertical).

    Lined paper gives dozens of strong Hough peaks. Ranking by votes alone would
    keep the ruled lines, so lines are ranked by their page-border evidence.
    """
    h, w = edges.shape
    found = cv2.HoughLines(edges, 1, np.pi / 180, int(0.10 * max(h, w)))
    groups = {"h": [], "v": []}
    for rho, theta in ([] if found is None else np.asarray(found).reshape(-1, found.shape[-1])[:, :2]):
        if rho < 0:
            rho, theta = -rho, theta - np.pi
        g = groups["h" if abs(np.sin(theta)) > np.sin(np.pi / 4) else "v"]
        if len(g) < 80 and all(abs(rho - r) > 10 or abs(theta - t) > 0.05 for r, t in g):
            g.append((float(rho), float(theta)))

    def best(lines, horizontal):
        if not lines:
            return []
        rho, theta = np.array(lines).T
        c, s = np.cos(theta), np.sin(theta)
        if horizontal:
            ends = [np.stack([np.full_like(rho, x), (rho - x * c) / s], -1) for x in (0, w - 1)]
        else:
            ends = [np.stack([(rho - y * s) / c, np.full_like(rho, y)], -1) for y in (0, h - 1)]
        hits = border_hits(*ends, edges, lab, samples=120)[0].sum(axis=1)
        return [lines[i] for i in np.argsort(-hits, kind="stable")[:keep]]

    return best(groups["h"], True), best(groups["v"], False)


def detect_hough(edges, lab, cfg):
    """Stretch goal: intersect Hough lines and keep the best-supported quad.

    The photo frame is added as four extra lines, so a page that runs out of
    the picture can still be found (and is then reported as cut off).
    """
    hs, vs = hough_lines(edges, lab)
    H, W = edges.shape
    hs = hs + [(cfg.pad, np.pi / 2), (H - 1 - cfg.pad, np.pi / 2)]
    vs = vs + [(cfg.pad, 0.0), (W - 1 - cfg.pad, 0.0)]

    def cross(a, b):
        A = np.array([[np.cos(a[1]), np.sin(a[1])], [np.cos(b[1]), np.sin(b[1])]])
        return np.linalg.solve(A, [a[0], b[0]]) if abs(np.linalg.det(A)) > 0.1 else None

    grid = {(i, j): cross(h, v) for i, h in enumerate(hs) for j, v in enumerate(vs)}
    quads = []
    for i, k in combinations(range(len(hs)), 2):
        for j, m in combinations(range(len(vs)), 2):
            p = [grid[i, j], grid[i, m], grid[k, m], grid[k, j]]
            if any(q is None for q in p):
                continue
            p = np.float32(p)
            if (p < -5).any() or (p[:, 0] > W + 5).any() or (p[:, 1] > H + 5).any():
                continue
            if cv2.isContourConvex(p.reshape(-1, 1, 2)):
                quads.append(p)
    if not quads:
        return None
    quads = np.array(quads)
    area = quad_area(quads) / edges.size
    score = np.where(area >= cfg.min_area, selection_score(quads, edges, lab, (CARD_RATIO, BODY_RATIO) if cfg.card else ()), 0)
    if score.max() <= 0:
        return None
    if cfg.card:                       # keep several candidates for fit_card
        top = np.argsort(-score)[:300]
        return [order_corners(q) for q in quads[top[score[top] > 0]]]
    return order_corners(quads[score.argmax()])


@dataclass
class Detection:
    corners: np.ndarray        # full-resolution coordinates, or None
    confidence: float
    method: str
    edges: np.ndarray
    blurred: np.ndarray
    warnings: list


def detect(image, cfg=None):
    """Find the page corners and say how far the result can be trusted."""
    cfg = cfg or Config()
    blurred, edges, lab, scale = edge_map(image, cfg)
    options = []
    if cfg.method in ("contour", "auto"):
        options.append(("contour", detect_contour(edges, cfg)))
    if cfg.method in ("hough", "auto"):
        options.append(("hough", detect_hough(edges, lab, cfg)))
    options = [(m, q) for m, q in options if q is not None]
    if not options:
        return Detection(None, 0.0, "none", edges, blurred, ["No page outline found"])

    if cfg.card:
        quads = [q for m, found in options for q in (found if m == "hough" else [found])] + detect_regions(lab, cfg)
        quad, conf = fit_card(quads, edges, lab)
        method = "card layout"
    else:
        best = int(np.argmax([selection_score(q, edges, lab)[0] for _, q in options]))
        method, quad = options[best]
        conf = float(confidence(quad, edges, lab)[0])

    h, w = image.shape[:2]
    corners = ((quad - cfg.pad) / scale).clip([0, 0], [w - 1, h - 1]).astype(np.float32)
    warnings = []
    if conf < cfg.accept:
        warnings.append("Low confidence: check the corners")
    margin = 0.006 * max(h, w)
    if ((corners < margin) | (corners > np.array([w, h]) - margin)).any():
        warnings.append("Page touches the photo border: part of it may be cut off")
    return Detection(corners, conf, method, edges, blurred, warnings)


# ---------------------------------------------------------------- clean-up
def clean_scan(page, cfg=None):
    """Adaptive threshold: each pixel is compared with its own neighbourhood,
    so shadows do not turn black as they would with one global threshold."""
    cfg = cfg or Config()
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) if page.ndim == 3 else page
    scale = 1600 / max(gray.shape)            # fixed size keeps block_size meaningful
    gray = cv2.resize(gray, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, cfg.block_size, cfg.C)


def scan(image, cfg=None, corners=None):
    """Full pipeline. Pass `corners` to override automatic detection."""
    cfg = cfg or Config()
    det = detect(image, cfg)
    if corners is not None:
        det.corners, det.method = order_corners(corners), "manual"
        det.confidence, det.warnings = 1.0, []
    if det.corners is None:
        return det, None, None
    page, _ = rectify(image, det.corners)
    return det, page, clean_scan(page, cfg)


def draw_corners(image, corners, color=(0, 200, 0)):
    out = image.copy()
    t = max(2, max(image.shape[:2]) // 250)
    if corners is not None:
        c = np.rint(corners).astype(int)
        cv2.polylines(out, [c.reshape(-1, 1, 2)], True, color, t, cv2.LINE_AA)
        for p in c:
            cv2.circle(out, tuple(int(v) for v in p), t * 3, (0, 0, 255), -1, cv2.LINE_AA)
    return out
