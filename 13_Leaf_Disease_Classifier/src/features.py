"""Hand-made colour and texture features for the classical baseline."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


def color_features(bgr):
    """Histogram of hue, saturation and value, plus mean and spread of each."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    parts = []
    for c, (bins, top) in enumerate([(24, 180), (12, 256), (12, 256)]):
        h = cv2.calcHist([hsv], [c], None, [bins], [0, top]).ravel()
        parts.append(h / h.sum())
    parts.append(hsv.reshape(-1, 3).mean(0) / 255)
    parts.append(hsv.reshape(-1, 3).std(0) / 255)
    return np.concatenate(parts)


def texture_features(bgr):
    """Local binary patterns (fine texture) and co-occurrence statistics."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    parts = []
    for r in (1, 3):
        lbp = local_binary_pattern(gray, 8, r, method="uniform")
        parts.append(np.histogram(lbp, bins=10, range=(0, 10), density=True)[0])
    glcm = graycomatrix(gray // 8, [1, 3], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
    for prop in ("contrast", "homogeneity", "energy", "correlation"):
        parts.append(graycoprops(glcm, prop).ravel())
    return np.concatenate(parts)


def border_features(bgr):
    """Only 8 pixels from the photo border: they never show the disease itself.
    Used to measure how much the photo background gives the answer away."""
    small = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA)
    pts = [(1, 1), (1, 32), (1, 62), (32, 1), (32, 62), (62, 1), (62, 32), (62, 62)]
    return np.concatenate([small[y, x] for y, x in pts]) / 255.0
