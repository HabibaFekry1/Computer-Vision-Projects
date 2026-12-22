"""Panorama from any number of unordered photos.

features -> matching + ratio test -> RANSAC homography -> automatic order
-> warping (plane or cylinder) -> exposure correction -> feather or multi-band blending
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Settings:
    """Tuned values. See the experiments in the README."""
    detector: str = "sift"         # sift or orb
    features: int = 4000
    ratio: float = 0.75            # ratio test: lower = fewer but safer matches
    ransac: float = 3.0            # pixels a correct match may be off
    projection: str = "auto"       # plane, cylinder or auto
    blend: str = "multiband"       # none, feather or multiband
    bands: int = 5
    exposure: bool = True
    work: int = 1200               # long side of the photos used for stitching


def find_features(img, s):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = cv2.SIFT_create(s.features) if s.detector == "sift" else cv2.ORB_create(s.features)
    k, d = f.detectAndCompute(gray, None)
    return np.float32([p.pt for p in k]).reshape(-1, 2), d


def match(a, b, s):
    """Nearest neighbours that pass Lowe's ratio test: the best match must be clearly
    better than the second best, otherwise the feature is not distinctive."""
    if a[1] is None or b[1] is None or len(a[0]) < 8 or len(b[0]) < 8:
        return np.empty((0, 2), int)
    m = cv2.BFMatcher(cv2.NORM_L2 if s.detector == "sift" else cv2.NORM_HAMMING).knnMatch(a[1], b[1], k=2)
    best = {}
    for p in m:
        if len(p) == 2 and p[0].distance < s.ratio * p[1].distance:
            old = best.get(p[0].trainIdx)
            if old is None or p[0].distance < old[1]:        # each feature is used once
                best[p[0].trainIdx] = (p[0].queryIdx, p[0].distance)
    return np.array([(q, t) for t, (q, _) in best.items()], int).reshape(-1, 2)


def pair(a, b, s):
    """Homography from photo a to photo b with match statistics, or None."""
    m = match(a, b, s)
    if len(m) < 8:
        return None
    p, q = a[0][m[:, 0]], b[0][m[:, 1]]
    H, inl = cv2.findHomography(p, q, cv2.RANSAC, s.ransac, maxIters=5000, confidence=.999)
    if H is None:
        return None
    inl = inl.ravel() > 0
    n = int(inl.sum())
    # Brown and Lowe (2007): enough inliers for the number of matches means a real overlap
    if n < 8 + .3 * len(m):
        return None
    err = np.linalg.norm(cv2.perspectiveTransform(p[None, inl], H)[0] - q[inl], axis=1)
    return dict(H=H, matches=len(m), inliers=n, ratio=n / len(m), rmse=float(np.sqrt((err ** 2).mean())), p=p, q=q, inl=inl)


def all_pairs(feats, s):
    out = {}
    for i in range(len(feats)):
        for j in range(i + 1, len(feats)):
            r = pair(feats[i], feats[j], s)
            if r:
                out[i, j] = r
    return out


def spanning_tree(n, pairs):
    """Connect photos through their strongest overlaps. The start is the photo in the
    middle of the tree, so errors add up over as few steps as possible."""
    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    links = {i: {} for i in range(n)}
    for (i, j), r in sorted(pairs.items(), key=lambda e: -e[1]["inliers"]):
        if root(i) != root(j):
            parent[root(i)] = root(j)
            links[i][j] = links[j][i] = r["inliers"]
    group = max(({i for i in range(n) if root(i) == k} for k in {root(i) for i in range(n)}), key=len)

    def depths(start):
        d, todo = {start: 0}, [start]
        for x in todo:
            for y in links[x]:
                if y not in d:
                    d[y] = d[x] + 1
                    todo.append(y)
        return d

    start = min(group, key=lambda i: max(depths(i).values()))
    return start, links, sorted(group)


def chain(start, links, step):
    """Transform of every photo into the frame of `start`. step(i, j): photo i -> photo j."""
    T, todo = {start: np.eye(3)}, [start]
    for x in todo:
        for y in links[x]:
            if y not in T:
                T[y] = T[x] @ step(y, x)
                T[y] /= T[y][2, 2]
                todo.append(y)
    return T


def focal_length(pairs, shape):
    """Focal length in pixels from the homographies of a rotating camera (Szeliski 2006)."""
    h, w = shape[:2]
    C = np.array([[1, 0, w / 2], [0, 1, h / 2], [0, 0, 1]])
    found = []
    for r in pairs.values():
        a = np.linalg.inv(C) @ r["H"] @ C
        a = (a / a[2, 2]).ravel()
        d1, d2 = a[6] * a[7], (a[7] - a[6]) * (a[7] + a[6])
        for num, den in ((-(a[0] * a[1] + a[3] * a[4]), d1), (a[0] ** 2 + a[3] ** 2 - a[1] ** 2 - a[4] ** 2, d2)):
            if abs(den) > 1e-12 and num / den > 0:
                found.append(np.sqrt(num / den))
    ok = [f for f in found if .4 * w < f < 6 * w]
    return float(np.median(ok)) if ok else None


def to_cylinder(p, f, shape):
    h, w = shape[:2]
    x, y = (p[:, 0] - w / 2) / f, (p[:, 1] - h / 2) / f
    return np.float32(np.c_[f * np.arctan(x) + w / 2, f * y / np.sqrt(x * x + 1) + h / 2])


def cylinder_warp(img, f):
    """Inverse warping: for each output pixel, look up where it comes from."""
    h, w = img.shape[:2]
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    a = (u - w / 2) / f
    x, y = np.tan(a) * f + w / 2, (v - h / 2) / np.cos(a) + h / 2
    out = cv2.remap(img, np.float32(x), np.float32(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    mask = ((x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)).astype(np.uint8) * 255
    return out, mask


def extent(T, shapes):
    c = [cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), T[i])[0] for i, (h, w) in shapes.items()]
    c = np.vstack(c)
    return c.min(0), c.max(0)


def exposure_gains(imgs, masks):
    """One brightness factor per photo so that overlapping areas agree (least squares)."""
    n = len(imgs)
    A, b = np.eye(n) * 0, np.zeros(n)
    small = [cv2.resize(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA).astype(float) for i in imgs]
    sm = [cv2.resize(m, None, fx=.25, fy=.25, interpolation=cv2.INTER_NEAREST) > 0 for m in masks]
    for i in range(n):
        for j in range(n):
            o = sm[i] & sm[j]
            N = o.sum()
            if i == j or N < 50:
                continue
            Ii, Ij = small[i][o].mean(), small[j][o].mean()
            A[i, i] += 2 * N * Ii * Ii / 100 + N / .01
            A[i, j] -= 2 * N * Ii * Ij / 100
            b[i] += N / .01
    A[np.diag_indices(n)] += 1e-3
    b += 1e-3
    return np.linalg.solve(A, b).clip(.5, 2)


def weights(masks):
    """Distance of every pixel to the border of its photo."""
    pad = [cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 3)[1:-1, 1:-1] for m in masks]
    return np.stack(pad)


def blend(imgs, masks, s):
    W = weights(masks)
    any_ = W.max(0) > 0
    if s.blend == "none":                                       # later photos cover earlier ones
        out = np.zeros_like(imgs[0])
        for i, m in zip(imgs, masks):
            out[m > 0] = i[m > 0]
        return out, any_
    if s.blend == "feather":
        t = np.maximum(W.sum(0), 1e-6)
        out = sum(i.astype(np.float32) * (w / t)[..., None] for i, w in zip(imgs, W))
        return out.clip(0, 255).astype(np.uint8), any_
    # Multi-band: fine detail switches quickly at the seam, broad brightness changes slowly.
    best = W.argmax(0)
    h, w = any_.shape
    k = 2 ** s.bands
    H, Wd = -(-h // k) * k, -(-w // k) * k
    num = den = None
    for n, (img, m) in enumerate(zip(imgs, masks)):
        g = cv2.copyMakeBorder(img, 0, H - h, 0, Wd - w, cv2.BORDER_REFLECT).astype(np.float32)
        a = cv2.copyMakeBorder(((best == n) & any_).astype(np.float32), 0, H - h, 0, Wd - w, cv2.BORDER_CONSTANT, value=0)
        lap, mask = [], [a]
        for _ in range(s.bands):
            down = cv2.pyrDown(g)
            lap.append(g - cv2.pyrUp(down, dstsize=g.shape[1::-1]))
            g = down
            mask.append(cv2.pyrDown(mask[-1]))
        lap.append(g)
        if num is None:
            num, den = [l * 0 for l in lap], [x * 0 for x in mask]
        for i, (l, x) in enumerate(zip(lap, mask)):
            num[i] += l * x[..., None]
            den[i] += x
    out = num[-1] / (den[-1][..., None] + 1e-5)
    for l, d in zip(num[-2::-1], den[-2::-1]):
        out = cv2.pyrUp(out, dstsize=l.shape[1::-1]) + l / (d[..., None] + 1e-5)
    out = out[:h, :w].clip(0, 255).astype(np.uint8)
    out[~any_] = 0
    return out, any_


def crop(img, mask):
    """Largest rectangle without black corners (greedy: remove the worst side first)."""
    k = .1
    m = cv2.resize(mask.astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_AREA) > 0
    y0, y1, x0, x1 = 0, m.shape[0], 0, m.shape[1]
    while y1 - y0 > 4 and x1 - x0 > 4 and not m[y0:y1, x0:x1].all():
        v = m[y0:y1, x0:x1]
        bad = [(~v[0]).mean(), (~v[-1]).mean(), (~v[:, 0]).mean(), (~v[:, -1]).mean()]
        i = int(np.argmax(bad))
        y0, y1, x0, x1 = y0 + (i == 0), y1 - (i == 1), x0 + (i == 2), x1 - (i == 3)
    return img[int((y0 + 1) / k):int((y1 - 1) / k), int((x0 + 1) / k):int((x1 - 1) / k)]


def stitch(photos, s=None):
    """Returns a dictionary with the panorama and all intermediate results. Raises ValueError."""
    s = s or Settings()
    k = min(1, s.work / max(max(p.shape[:2]) for p in photos))
    imgs = [cv2.resize(p, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else p for p in photos]
    feats = [find_features(i, s) for i in imgs]
    pairs = all_pairs(feats, s)
    start, links, used = spanning_tree(len(imgs), pairs)
    if len(used) < 2:
        raise ValueError("No overlapping photos found. Take photos with about 40 % overlap.")

    def plane(i, j):
        return pairs[i, j]["H"] if (i, j) in pairs else np.linalg.inv(pairs[j, i]["H"])

    T = chain(start, links, plane)
    lo, hi = extent(T, {i: imgs[i].shape[:2] for i in used})
    f, mode = None, s.projection
    if mode == "auto":                                          # a plane stretches wide views too much
        mode = "plane" if (hi - lo).max() < 4.5 * max(imgs[0].shape[:2]) and all(T[i][2, 2] > 0 and np.linalg.det(T[i]) > .2 for i in used) \
            and max(np.linalg.det(T[i]) for i in used) < 5 else "cylinder"
    masks = [np.full(i.shape[:2], 255, np.uint8) for i in imgs]
    if mode == "cylinder":
        f = focal_length({e: r for e, r in pairs.items() if e[1] in links[e[0]]}, imgs[0].shape) or imgs[0].shape[1] * 1.2
        # On a cylinder a camera rotation is a simple shift, so a similarity transform is enough.
        def cyl(i, j):
            r = pairs[i, j] if (i, j) in pairs else pairs[j, i]
            a, b = (r["p"], r["q"]) if (i, j) in pairs else (r["q"], r["p"])
            M, _ = cv2.estimateAffinePartial2D(to_cylinder(a[r["inl"]], f, imgs[i].shape), to_cylinder(b[r["inl"]], f, imgs[j].shape),
                                               method=cv2.RANSAC, ransacReprojThreshold=s.ransac)
            return np.vstack([M, [0, 0, 1]])
        T = chain(start, links, cyl)
        warped = [cylinder_warp(i, f) for i in imgs]
        imgs, masks = [w[0] for w in warped], [w[1] for w in warped]
        lo, hi = extent(T, {i: imgs[i].shape[:2] for i in used})
    size = np.ceil(hi - lo).astype(int)
    if size.max() > 14000 or size.min() < 50:
        raise ValueError("The panorama would be too distorted. Try the cylinder projection.")
    S = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]])
    dst = tuple(int(v) for v in size)
    layers = [cv2.warpPerspective(imgs[i], S @ T[i], dst, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) for i in used]
    covers = [cv2.erode(cv2.warpPerspective(masks[i], S @ T[i], dst, flags=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8)) for i in used]
    gains = exposure_gains(layers, covers) if s.exposure else np.ones(len(used))
    layers = [np.clip(l.astype(np.float32) * g, 0, 255).astype(np.uint8) for l, g in zip(layers, gains)]
    pano, cover = blend(layers, covers, s)
    centre = {i: float(cv2.perspectiveTransform(np.float32([[[imgs[i].shape[1] / 2, imgs[i].shape[0] / 2]]]), T[i])[0, 0, 0]) for i in used}
    return dict(panorama=pano, cropped=crop(pano, cover), used=used, order=sorted(used, key=centre.get), pairs=pairs, links=links, T=T, S=S,
                projection=mode, focal=f, gains=gains, layers=layers, covers=covers, images=imgs, features=feats)
