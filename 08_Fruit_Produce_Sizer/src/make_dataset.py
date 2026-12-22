"""Render photos of produce on a table with a virtual, imperfect phone camera.

Every pixel ray is intersected with the table and with 3D ellipsoids, so the
perspective is physically correct and the true sizes are known.
Usage:  python src/make_dataset.py
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W, H = 1280, 960
K = np.array([[1180, 0, 655], [0, 1175, 470], [0, 0, 1.]])       # true camera (unknown to the program)
DIST = np.array([-0.22, 0.09, 0.0008, -0.0006, 0])               # barrel distortion
CARD = (85.60, 53.98)
# length, width in mm (low, high) and BGR colours
KINDS = {"tomato": ((58, 78), (.92, 1.0), [(40, 45, 200), (50, 130, 225), (70, 160, 110)]),
         "lemon": ((68, 88), (.68, .78), [(60, 205, 235)]),
         "date": ((32, 46), (.48, .60), [(35, 50, 95)]),
         "orange": ((66, 84), (.95, 1.0), [(30, 130, 240)]),
         "cucumber": ((110, 150), (.24, .30), [(50, 110, 60)])}
BOARD, SQUARE = (9, 6), 25.0


def pose(height, tilt, spin, target=(0, 0)):
    """Camera looking at `target` on the table (z = 0) from `height` mm."""
    t, s = np.radians(tilt), np.radians(spin)
    d = np.array([np.sin(t) * np.cos(s), np.sin(t) * np.sin(s), -np.cos(t)])
    C = np.array([*target, 0.]) - d * height / np.cos(t)
    x = np.cross([0, 1, 0], d) * -1
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(d, x), d])
    return R, -R @ C, C


def rays():
    """Direction of every pixel in camera coordinates, with lens distortion undone."""
    p = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).reshape(-1, 1, 2).astype(np.float64)
    u = cv2.undistortPoints(p, K, DIST, criteria=(cv2.TERM_CRITERIA_COUNT, 30, 0)).reshape(-1, 2)
    return np.c_[u, np.ones(len(u))]


def table_points(R, C, D):
    d = D @ R
    return C + d * (-C[2] / d[:, 2])[:, None], d


def render(items, card_at, R, C, D, rng, table, light=(.35, .25, -.9), uneven=0):
    P, d = table_points(R, C, D)
    X, Y = P[:, 0], P[:, 1]
    img = np.ones((len(P), 3)) * table
    img *= (1 + .035 * cv2.GaussianBlur(rng.normal(0, 1, (H, W)), (0, 0), 1.2).reshape(-1, 1) * 2)
    cx, cy, a = card_at
    u = (X - cx) * np.cos(a) + (Y - cy) * np.sin(a)
    v = -(X - cx) * np.sin(a) + (Y - cy) * np.cos(a)
    on = (abs(u) < CARD[0] / 2) & (abs(v) < CARD[1] / 2)
    img[on] = (238, 240, 240)
    L = np.array(light) / np.linalg.norm(light)
    for it in items:                                            # soft contact shadow on the table
        q = np.hypot(((X - it["x"] - 6) * np.cos(it["a"]) + (Y - it["y"] - 5) * np.sin(it["a"])) / (it["L"] / 2),
                     (-(X - it["x"] - 6) * np.sin(it["a"]) + (Y - it["y"] - 5) * np.cos(it["a"])) / (it["W"] / 2))
        img *= (1 - .45 * np.clip(1.25 - q, 0, 1) / 1.25)[:, None]
    for it in items:
        ax = np.array([it["L"], it["W"], it["W"]]) / 2
        ca, sa = np.cos(it["a"]), np.sin(it["a"])
        M = np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]])
        o = (M @ (C - [it["x"], it["y"], it["W"] / 2])) / ax
        r = (d @ M.T) / ax
        A, B, Q = (r * r).sum(1), 2 * r @ o, o @ o - 1
        disc = B * B - 4 * A * Q
        hit = disc > 0
        t = (-B[hit] - np.sqrt(disc[hit])) / (2 * A[hit])
        n = (o + r[hit] * t[:, None]) / ax
        n = n @ M
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        diff = np.clip(-(n @ L), 0, 1)
        view = d[hit] / np.linalg.norm(d[hit], axis=1, keepdims=True)
        spec = np.clip(-((L - 2 * (n @ L)[:, None] * n) * view).sum(1), 0, 1) ** 40
        img[hit] = np.array(it["color"]) * (.38 + .72 * diff)[:, None] + 110 * spec[:, None]
    img = img.reshape(H, W, 3)
    if uneven:
        img *= (1.1 - uneven * np.linspace(0, 1, W))[None, :, None]
    img = cv2.GaussianBlur(img, (0, 0), .9) + rng.normal(0, 3, img.shape)
    return img.clip(0, 255).astype(np.uint8)


def calibration_views(D, rng):
    """12 photos of a printed 10 x 7 chessboard from different angles."""
    out = ROOT / "dataset" / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    for i in range(12):
        R, t, C = pose(rng.uniform(280, 420), rng.uniform(8, 38), rng.uniform(0, 360), rng.uniform(-60, 60, 2))
        P, _ = table_points(R, C, D)
        gx, gy = np.floor(P[:, 0] / SQUARE + 5), np.floor(P[:, 1] / SQUARE + 3.5)
        inside = (gx >= 0) & (gx < 10) & (gy >= 0) & (gy < 7)
        page = (abs(P[:, 0]) < 145) & (abs(P[:, 1]) < 105)
        v = np.where(inside & ((gx + gy) % 2 == 0), 25, np.where(page, 232, 105)).astype(np.float64).reshape(H, W)
        v = cv2.GaussianBlur(v, (0, 0), .9) + rng.normal(0, 3, (H, W))
        cv2.imwrite(str(out / f"board_{i + 1:02d}.jpg"), v.clip(0, 255).astype(np.uint8), [1, 92])


def main():
    rng, D = np.random.default_rng(808), rays()
    calibration_views(D, rng)
    out = ROOT / "dataset" / "photos"
    out.mkdir(exist_ok=True)
    rows = []
    conds = ("overhead", "tilted", "uneven", "colored_table")
    for i in range(24):
        cond, split = conds[i % 4], "tune" if i < 8 else "test"
        h = float(rng.uniform(420, 600))
        R, t, C = pose(h, rng.uniform(14, 24) if cond == "tilted" else rng.uniform(0, 4), rng.uniform(0, 360))
        table = np.array([(205, 205, 200), (165, 185, 200)][i % 2] if cond != "colored_table" else (150, 110, 70), float) * .82
        reach = h * .40
        items, tries = [], 0
        card = (rng.uniform(-60, 60), -reach * .55, rng.uniform(-.3, .3))
        while len(items) < 4 and tries < 3000:
            tries += 1
            kind = str(rng.choice(list(KINDS)))
            lr, wr, cols = KINDS[kind]
            L = rng.uniform(*lr)
            c = int(rng.integers(len(cols)))
            it = dict(kind=kind, L=L, W=L * rng.uniform(*wr), x=rng.uniform(-reach, reach) * 1.0, y=rng.uniform(-reach * .55, reach * .62),
                      a=rng.uniform(0, np.pi), color=cols[c], stage=("ripe", "turning", "green")[c] if kind == "tomato" else "")
            ok = all(np.hypot(it["x"] - o["x"], it["y"] - o["y"]) > (it["L"] + o["L"]) / 2 + 12 for o in items)
            ok &= np.hypot(it["x"] - card[0], it["y"] - card[1]) > L / 2 + 58
            p, _ = cv2.projectPoints(np.float64([[it["x"], it["y"], it["W"] / 2]]), cv2.Rodrigues(R)[0], t, K, DIST)
            m = L * .62 * K[0, 0] / (h * .93)
            u, v = p.ravel()
            if ok and m < u < W - m and m < v < H - m:
                items.append(dict(it, u=u, v=v))
        img = render(items, card, R, C, D, rng, table, uneven=.55 if cond == "uneven" else 0)
        name = f"{split}_{i + 1:02d}_{cond}.jpg"
        cv2.imwrite(str(out / name), img, [1, 92])
        rows += [[name, split, cond, it["kind"], it["stage"], round(it["L"], 2), round(it["W"], 2), round(it["u"], 1), round(it["v"], 1)] for it in items]
    with open(ROOT / "dataset" / "ground_truth.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("image,split,condition,kind,stage,length_mm,width_mm,x,y".split(","))
        w.writerows(rows)
    (ROOT / "dataset" / "true_camera.json").write_text(json.dumps(dict(K=K.tolist(), dist=DIST.tolist()), indent=1))
    print("24 photos,", len(rows), "items, 12 calibration views")


if __name__ == "__main__":
    main()
