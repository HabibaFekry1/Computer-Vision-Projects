"""Evaluation metrics."""
import cv2
import numpy as np


def corner_error(found, true, shape):
    """Mean distance between found and true corners, in % of the image diagonal."""
    if found is None:
        return float("nan")
    return float(np.linalg.norm(found - true, axis=1).mean() / np.hypot(*shape[:2]) * 100)


def iou(found, true):
    """Overlap of the two page outlines: intersection area / union area."""
    if found is None:
        return 0.0
    a, b = np.float32(found), np.float32(true)
    inter = cv2.intersectConvexConvex(a, b)[0]
    return float(inter / (cv2.contourArea(a) + cv2.contourArea(b) - inter))


def cer(read, truth):
    """Character error rate: edits needed to turn `read` into `truth` / its length."""
    a, b = " ".join(read.split()), " ".join(truth.split())
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1] / len(b)
