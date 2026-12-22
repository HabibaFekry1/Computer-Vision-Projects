"""Create simulated variants of the original photos for robustness testing.

The variants are NOT new photographs. Each one applies a known change, so its
true corners are computed exactly from the corners marked on the original.
Usage:  python src/make_variants.py
"""
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LONG_SIDE = 1600


def read_truth(path):
    with open(path, newline="") as f:
        return {r["image"]: np.float32([float(v) for k, v in r.items() if k != "image"]).reshape(4, 2)
                for r in csv.DictReader(f)}


def shadow(img, rng):
    """Dark diagonal band with a soft edge, as if a hand blocks the lamp."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.int32([[0, h * .25], [w, h * .55], [w, h], [0, h]])], 255)
    soft = cv2.GaussianBlur(mask, (0, 0), w * 0.03).astype(np.float32) / 255
    return (img * (1 - 0.6 * soft[..., None])).astype(np.uint8)


def dim_noise(img, rng):
    """Low light: 35 % brightness plus sensor noise."""
    return (img * 0.35 + rng.normal(0, 7, img.shape)).clip(0, 255).astype(np.uint8)


def defocus(img, rng):
    return cv2.GaussianBlur(img, (0, 0), 4)


def warp(img, corners, H):
    h, w = img.shape[:2]
    out = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return out, cv2.perspectiveTransform(corners[None], H)[0]


def rotate_matrix(w, h):
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 15, 0.72)
    return np.vstack([M, [0, 0, 1]])


def tilt_matrix(w, h):
    """The far (top) edge shrinks, as when the camera is held low."""
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[.24 * w, .16 * h], [.76 * w, .16 * h], [.95 * w, .92 * h], [.05 * w, .92 * h]])
    return cv2.getPerspectiveTransform(src, dst)


def main():
    rng = np.random.default_rng(381)
    out_dir = ROOT / "dataset" / "simulated"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, corners in read_truth(ROOT / "dataset" / "ground_truth.csv").items():
        img = cv2.imread(str(ROOT / "dataset" / "original" / name))
        s = LONG_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        corners = corners * s
        h, w = img.shape[:2]
        made = {f.__name__: (f(img, rng), corners) for f in (shadow, dim_noise, defocus)}
        if corners.min() > 2:       # a cut-off page cannot be moved realistically
            made["rotate"] = warp(img, corners, rotate_matrix(w, h))
            made["tilt"] = warp(img, corners, tilt_matrix(w, h))
        for kind, (im, c) in made.items():
            file = f"{Path(name).stem}__{kind}.jpg"
            cv2.imwrite(str(out_dir / file), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
            rows.append([file, *np.round(c.ravel(), 1)])
    with open(ROOT / "dataset" / "ground_truth_simulated.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow("image,tl_x,tl_y,tr_x,tr_y,br_x,br_y,bl_x,bl_y".split(","))
        wr.writerows(rows)
    print(f"Wrote {len(rows)} simulated images to {out_dir}")


if __name__ == "__main__":
    main()
