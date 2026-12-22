"""Simulate photos of a basketball court taken from the stands.

    python src/make_dataset.py
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from court import B, L, draw_court, project

ROOT = Path(__file__).resolve().parent.parent
W, H = 1280, 720
CONDITIONS = ("clean", "players", "worn", "uneven")
FLOORS = [((110, 165, 205), (60, 90, 170)), ((95, 140, 180), (150, 90, 45)), ((120, 130, 70), (70, 80, 160)), ((150, 120, 80), (70, 110, 190))]


def camera(rng, half):
    """Homography metres -> pixels for a camera in the stands. Also returns K [R|t]."""
    f = rng.uniform(620, 760) if not half else rng.uniform(850, 1050)
    C = np.array([rng.uniform(8, 20) if not half else rng.uniform(4, 9), B + rng.uniform(9, 14), rng.uniform(6, 11)])
    target = np.array([L / 2 + rng.uniform(-1, 1) if not half else rng.uniform(5.5, 7.5), B / 2 + rng.uniform(-1, .5), 0])
    z = target - C
    z /= np.linalg.norm(z)
    # Court axes as in the drawing: x to the right, y towards the viewer.
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    y = np.cross(x, z)
    roll = np.radians(rng.uniform(-2, 2))
    R = np.stack([np.cos(roll) * x + np.sin(roll) * y, -np.sin(roll) * x + np.cos(roll) * y, z])
    P = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]) @ np.c_[R, -R @ C]
    return P


def main():
    rng = np.random.default_rng(606)
    out = ROOT / "dataset" / "photos"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    n = 0
    while n < 24:
        cond, half = CONDITIONS[n % 4], n % 3 == 2
        P = camera(rng, half)
        G = P[:, [0, 1, 3]]                                     # floor plane z = 0
        corners = project(G, [(0, 0), (L, 0), (L, B), (0, B)])
        visible = ((corners > 8) & (corners < (W - 8, H - 8))).all(1).sum()
        if not half and visible < 3 or half and visible < 1:
            continue
        floor, key = FLOORS[int(rng.integers(4))]
        top, M = draw_court(60, 3.0, floor, key, (235, 240, 240))
        top = top.astype(np.float32)
        planks = np.repeat(rng.normal(1, .035, (top.shape[0] // 8 + 1, 1, 1)), 8, axis=0)[:top.shape[0]]
        top *= planks
        if cond == "worn":                                      # paint is rubbed off in patches
            clean = np.float32(floor) * planks
            wear = cv2.GaussianBlur(rng.normal(0, 1, top.shape[:2]).astype(np.float32), (0, 0), 14)
            wear = np.clip((wear / wear.std() - .2) * 1.2, 0, .85)[..., None]
            top = top * (1 - wear) + clean * wear
        img = cv2.warpPerspective(top, G @ np.linalg.inv(M), (W, H), flags=cv2.INTER_AREA, borderValue=(70, 62, 58))
        if cond == "players":                                   # upright shapes that hide parts of the lines
            for _ in range(10):
                x, y = rng.uniform(1, L - 1), rng.uniform(1, B - 1)
                foot, head = (P @ [x, y, 0, 1]), (P @ [x, y, 1.9, 1])
                foot, head = foot[:2] / foot[2], head[:2] / head[2]
                h = foot[1] - head[1]
                c = [(40, 40, 200), (230, 230, 230)][int(rng.integers(2))]
                m = (foot + head) / 2
                cv2.ellipse(img, (int(m[0]), int(m[1])), (int(h * .17), int(h * .36)), 0, 0, 360, c, -1, cv2.LINE_AA)
                cv2.circle(img, (int(head[0]), int(head[1] + h * .08)), int(h * .09), (90, 120, 165), -1, cv2.LINE_AA)
                for d in (-1, 1):
                    cv2.line(img, (int(m[0]), int(m[1] + h * .25)), (int(foot[0] + d * h * .1), int(foot[1])), (90, 120, 165), max(int(h * .07), 2), cv2.LINE_AA)
        if cond == "uneven":
            yy, xx = np.mgrid[0:H, 0:W]
            img = img * (1.1 - .7 * xx / W)[..., None]
            c = project(G, [(rng.uniform(5, 20), rng.uniform(3, 12))])[0]       # lamp reflection
            img += 90 * np.exp(-(((xx - c[0]) / 90) ** 2 + ((yy - c[1]) / 35) ** 2))[..., None]
        img = cv2.GaussianBlur(img, (0, 0), .8) + rng.normal(0, 5, img.shape)
        name = f"{'tune' if n < 8 else 'test'}_{n + 1:02d}_{'half' if half else 'full'}_{cond}.jpg"
        cv2.imwrite(str(out / name), img.clip(0, 255).astype(np.uint8), [1, 90])
        rows.append([name, name[:4], "half" if half else "full", cond, json.dumps((G / G[2, 2]).tolist())])
        n += 1
    with open(ROOT / "dataset" / "ground_truth.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "view", "condition", "homography_metres_to_pixels"])
        w.writerows(rows)
    print(n, "photos written")


if __name__ == "__main__":
    main()
