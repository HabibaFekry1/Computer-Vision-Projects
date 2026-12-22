"""Download two public photo series and create the simulated series.

    python src/get_data.py            (needs git, downloads about 20 MB)

boat      6 photos turning across a river, used as real panorama
budapest  6 overlapping scans of a map, a flat scene
Source: github.com/opencv/opencv_extra, testdata/stitching
"""
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset"
MINE = ROOT.parent / "01_Document_Scanner" / "dataset" / "original"


def download():
    out = DATA / "opencv"
    names = [f"{n}{i}.jpg" for n in ("boat", "budapest") for i in range(1, 7)]
    if all((out / n[:-5] / n).exists() for n in names):
        return
    tmp = DATA / "opencv" / "_repo"
    shutil.rmtree(tmp, ignore_errors=True)
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "https://github.com/opencv/opencv_extra", str(tmp)], check=True)
    subprocess.run(["git", "-C", str(tmp), "checkout", "HEAD", "--", *[f"testdata/stitching/{n}" for n in names]], check=True)
    for n in names:
        (out / n[:-5]).mkdir(parents=True, exist_ok=True)
        img = cv2.imread(str(tmp / "testdata" / "stitching" / n))
        s = min(1, 1200 / max(img.shape[:2]))
        cv2.imwrite(str(out / n[:-5] / n), cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [1, 93])


def simulated_series(source, overlap, seed, count=4, size=(700, 520)):
    """Cut `count` overlapping views out of one photo, each with its own tilt, brightness and noise.

    Returns the views and the true homographies from the source photo to each view.
    """
    rng = np.random.default_rng(seed)
    w, h = size
    step = w * (1 - overlap)
    need = step * (count - 1) + w + 140
    s = max(need / source.shape[1], (h + 140) / source.shape[0])
    big = cv2.resize(source, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    y0 = (big.shape[0] - h) / 2
    views, Hs = [], []
    for i in range(count):
        x = 70 + i * step
        q = np.float32([[x, y0], [x + w, y0], [x + w, y0 + h], [x, y0 + h]]) + rng.uniform(-32, 32, (4, 2)).astype(np.float32)
        H = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        v = cv2.warpPerspective(big, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        v = np.clip(v * rng.uniform(.78, 1.12) + rng.normal(0, 3, v.shape), 0, 255).astype(np.uint8)
        views.append(v)
        Hs.append(H)
    return views, Hs


SOURCES = {"notebook": "notebook_cover.jpg", "notes": "notes_pipeline.jpg", "tricks": "notes_tricks.jpg"}


def sources():
    out = {}
    for name, f in SOURCES.items():
        img = cv2.rotate(cv2.imread(str(MINE / f)), cv2.ROTATE_90_COUNTERCLOCKWISE)
        out[name] = cv2.resize(img, (2000, 1500), interpolation=cv2.INTER_AREA)
    return out


def main():
    download()
    for k, (name, img) in enumerate(sources().items()):
        folder = DATA / "simulated" / name
        folder.mkdir(parents=True, exist_ok=True)
        views, Hs = simulated_series(img, .4, 300 + k)
        order = np.random.default_rng(k).permutation(4)          # shuffled on purpose
        for n, i in enumerate(order):
            cv2.imwrite(str(folder / f"view{n + 1}.jpg"), views[i], [1, 92])
        (folder / "truth.json").write_text(json.dumps(dict(source_to_view=[Hs[i].tolist() for i in order], left_to_right=[int(np.where(order == i)[0][0]) + 1 for i in range(4)])))
    print("Data ready in", DATA)


if __name__ == "__main__":
    main()
