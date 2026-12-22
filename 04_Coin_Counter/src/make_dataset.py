"""Simulate photos of Egyptian coins next to a white ID-1 card (85.60 x 53.98 mm).

Coin sizes follow the current circulation coins:
    25 piastres  21 mm  silver-coloured steel
    50 piastres  23 mm  brass-coloured
    1 pound      25 mm  two metals: brass centre, silver ring
Usage:  python src/make_dataset.py
"""
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DIAMETER = {"25pt": 21.0, "50pt": 23.0, "1EGP": 25.0}
VALUE = {"25pt": 0.25, "50pt": 0.50, "1EGP": 1.00}
SILVER, BRASS = np.array([188, 192, 190.]), np.array([92, 165, 205.])      # BGR
CARD_MM = (85.60, 53.98)
W, H, PX = 1600, 1200, 7.0                                                 # image size, pixels per mm
CONDITIONS = ("plain", "crowded", "tilted", "uneven", "textured", "warm")


def draw_coin(kind, rng, size=400):
    """One coin as (BGR image, alpha), drawn at high resolution."""
    y, x = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    r = np.hypot(x - c, y - c) / c
    img = np.empty((size, size, 3))
    img[:] = BRASS if kind == "50pt" else SILVER
    if kind == "1EGP":
        img[r < 0.68] = BRASS
    height = np.zeros((size, size), np.float32)                  # relief: rim, value, dots
    height[(r > .91) & (r < .985)] = 1
    text = np.zeros((size, size), np.uint8)
    label = {"25pt": "25", "50pt": "50", "1EGP": "1"}[kind]
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 4.2, 14)
    cv2.putText(text, label, (int(c - tw / 2), int(c + th / 2)), cv2.FONT_HERSHEY_DUPLEX, 4.2, 255, 14, cv2.LINE_AA)
    for a in np.linspace(0, 2 * np.pi, 40, endpoint=False):
        cv2.circle(text, (int(c + .8 * c * np.cos(a)), int(c + .8 * c * np.sin(a))), 5, 255, -1, cv2.LINE_AA)
    height = cv2.GaussianBlur(np.maximum(height, text / 255).astype(np.float32), (0, 0), 3)
    angle = rng.uniform(0, 360)
    height = cv2.warpAffine(height, cv2.getRotationMatrix2D((c, c), angle, 1), (size, size))
    shade = 1 + 7 * (cv2.Sobel(height, cv2.CV_32F, 1, 0) + cv2.Sobel(height, cv2.CV_32F, 0, 1)) / 8
    scratches = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 6)
    shade = shade.clip(.45, 1.5) * (1 + .5 * scratches) * rng.uniform(.8, 1.05)
    return (img * shade[..., None]).clip(0, 255), (np.clip((1 - r) * c, 0, 1)).astype(np.float32)


def paste(scene, img, alpha, cx, cy, d):
    s = img.shape[0]
    k = d / s
    small = cv2.GaussianBlur(img.astype(np.float32), (0, 0), max(.5 / k * .5, .1))
    M = np.float32([[k, 0, cx - d / 2 + k / 2 - .5], [0, k, cy - d / 2 + k / 2 - .5]])
    a = cv2.warpAffine(alpha, M, (W, H), flags=cv2.INTER_AREA)
    shadow = cv2.GaussianBlur(cv2.warpAffine(a, np.float32([[1, 0, 6], [0, 1, 7]]), (W, H)), (0, 0), 5)
    scene *= 1 - .45 * shadow[..., None]
    scene[:] = scene * (1 - a[..., None]) + cv2.warpAffine(small, M, (W, H)) * a[..., None]


def make_scene(cond, n, rng):
    if cond == "textured":
        t = cv2.imread(str(ROOT / "dataset" / "backgrounds" / f"{rng.choice(['desk', 'fabric'])}.jpg"))
        t = np.vstack([t, t[::-1]])
        t = np.hstack([t, t[:, ::-1]])
        scene = np.tile(t, (H // t.shape[0] + 1, W // t.shape[1] + 1, 1))[:H, :W].astype(np.float32) * .8
    else:
        scene = np.ones((H, W, 3), np.float32) * np.array([(95, 70, 50), (70, 80, 60), (60, 60, 75)][rng.integers(3)], np.float32)
        scene *= 1 + .03 * rng.normal(0, 1, (H, W, 1)).astype(np.float32)
    cw, ch = CARD_MM[0] * PX, CARD_MM[1] * PX
    card = np.zeros((H, W), np.uint8)
    box = cv2.boxPoints(((400, 330), (cw, ch), float(rng.uniform(-10, 10))))
    cv2.fillConvexPoly(card, np.int32(box * 16), 255, cv2.LINE_AA, 4)
    a = (card / 255.0)[..., None].astype(np.float32)
    scene = scene * (1 - a) + np.float32([236, 238, 238]) * a

    coins, tries = [], 0
    gap = 1.0 if cond == "crowded" else 1.12
    while len(coins) < n and tries < 5000:
        tries += 1
        kind = str(rng.choice(list(DIAMETER)))
        d = DIAMETER[kind] * PX
        if cond == "crowded" and coins and rng.random() < .8:     # place it touching another coin
            x0, y0, d0, _ = coins[rng.integers(len(coins))]
            t = rng.uniform(0, 2 * np.pi)
            x, y = x0 + np.cos(t) * (d + d0) / 2 * 1.01, y0 + np.sin(t) * (d + d0) / 2 * 1.01
        else:
            x, y = rng.uniform(150, W - 150), rng.uniform(150, H - 150)
        if not (130 < x < W - 130 and 130 < y < H - 130):
            continue
        if cv2.pointPolygonTest(box, (float(x), float(y)), True) > -d / 2 - 15:
            continue
        if all(np.hypot(x - u, y - v) >= gap * (d + e) / 2 for u, v, e, _ in coins):
            coins.append((x, y, d, kind))
    for x, y, d, kind in coins:
        paste(scene, *draw_coin(kind, rng), x, y, d)

    T = np.eye(3)
    if cond == "tilted":
        k = rng.uniform(.10, .16)
        T = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]),
                                        np.float32([[k * W, .1 * H], [W - k * W, .1 * H], [W, H], [0, H]]))
        scene = cv2.warpPerspective(scene, T, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[0:H, 0:W]
    g = .95 - .15 * xx / W
    if cond == "uneven":
        g = 1.05 - .75 * (xx / W * .7 + yy / H * .3)
    scene = scene * g[..., None]
    if cond == "warm":
        scene = scene * np.array([.62, .88, 1.08])
    scene = cv2.GaussianBlur(scene, (0, 0), 1.0) + rng.normal(0, 4, scene.shape)
    pts = cv2.perspectiveTransform(np.float32([[c[:2] for c in coins]]), T)[0]
    return scene.clip(0, 255).astype(np.uint8), [(c[3], *p) for c, p in zip(coins, pts)]


def main():
    out = ROOT / "dataset" / "photos"
    out.mkdir(parents=True, exist_ok=True)
    rng, rows = np.random.default_rng(44), []
    for i in range(30):
        cond, split = CONDITIONS[i % 6], "tune" if i < 12 else "test"
        img, coins = make_scene(cond, int(rng.integers(5, 14)), rng)
        name = f"{split}_{i + 1:02d}_{cond}.jpg"
        cv2.imwrite(str(out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        rows += [[name, split, cond, k, round(float(x), 1), round(float(y), 1)] for k, x, y in coins]
    with open(ROOT / "dataset" / "ground_truth.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "condition", "coin", "x", "y"])
        w.writerows(rows)
    print(f"30 images, {len(rows)} coins")


if __name__ == "__main__":
    main()
