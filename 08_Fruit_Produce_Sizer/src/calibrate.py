"""One-time camera calibration from photos of a printed chessboard.

    python src/calibrate.py dataset/calibration --cols 9 --rows 6 --square 25
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def find_boards(folder, cols, rows):
    """Inner chessboard corners of every photo, refined to sub-pixel accuracy."""
    found, size = {}, None
    for f in sorted(Path(folder).glob("*.jpg")):
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        size = g.shape[::-1]
        ok, c = cv2.findChessboardCorners(g, (cols, rows), flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            found[f.name] = cv2.cornerSubPix(g, c, (7, 7), (-1, -1), (3, 50, .001))
    return found, size


def calibrate(corners, size, cols, rows, square):
    """Zhang's method: returns reprojection error (pixels), camera matrix, distortion."""
    board = np.zeros((cols * rows, 3), np.float32)
    board[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    err, K, dist, _, _ = cv2.calibrateCamera([board] * len(corners), corners, size, None, None)
    return err, K, dist.ravel()


def load_camera(path=ROOT / "camera.json"):
    d = json.loads(Path(path).read_text())
    return np.array(d["K"]), np.array(d["dist"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square", type=float, default=25, help="square size in mm")
    ap.add_argument("--out", type=Path, default=ROOT / "camera.json")
    a = ap.parse_args()
    boards, size = find_boards(a.folder, a.cols, a.rows)
    if len(boards) < 5:
        raise SystemExit(f"Only {len(boards)} usable photos. Take at least 10 from different angles.")
    err, K, dist = calibrate(list(boards.values()), size, a.cols, a.rows, a.square)
    a.out.write_text(json.dumps(dict(K=K.tolist(), dist=dist.tolist(), size=size, error=err), indent=1))
    print(f"{len(boards)} photos used, reprojection error {err:.3f} px, focal length {K[0, 0]:.1f} / {K[1, 1]:.1f} px")
