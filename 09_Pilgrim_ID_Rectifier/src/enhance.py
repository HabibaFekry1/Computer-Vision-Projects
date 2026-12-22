"""Lighting correction for a rectified card.

Order:  white balance  ->  shadow removal (optional extra)  ->  CLAHE
"""
from dataclasses import dataclass

import cv2
import numpy as np

from corners import Config as CornerConfig
from corners import detect, order_corners, rectify

SIZE = (1000, 630)


@dataclass
class Settings:
    """Tuned values. See the experiments in the README."""
    wb: str = "white_patch"      # none, gray_world, white_patch, local_white
    percentile: float = 95       # brightness percentile treated as white
    flatten: bool = True         # divide by the estimated illumination
    clip: float = 1.0            # CLAHE clip limit (0 = off)
    tiles: int = 8               # CLAHE grid


def white_balance(img, method="white_patch", percentile=95):
    """Scale the B, G and R channels so a neutral reference becomes gray.

    gray_world:  assumes the average colour of the scene is gray
    white_patch: assumes the brightest area (the card paper) is white
    """
    x = img.astype(np.float32)
    if method == "none":
        return img
    if method == "gray_world":
        ref = x.reshape(-1, 3).mean(0)
        gain = ref.mean() / np.maximum(ref, 1)
    else:
        lum = x.mean(axis=2)
        ref = x[lum >= np.percentile(lum, percentile)].mean(0)
        gain = ref.max() / np.maximum(ref, 1)
    return (x * gain).clip(0, 255).astype(np.uint8)


def flatten_light(img, kernel=41):
    """Remove shadows: estimate the paper brightness around each pixel and divide by it.

    Closing removes dark text, a median filter smooths the rest while keeping the
    shadow edge sharp, so the edge disappears after the division.
    """
    out = []
    for ch in cv2.split(img):
        paper = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
        paper = cv2.medianBlur(paper, 31)
        out.append(cv2.divide(ch, np.maximum(paper, 12), scale=245))
    return cv2.merge(out)


def clahe(img, clip=1.0, tiles=8):
    """Local contrast on the lightness channel only, so colours do not shift."""
    if clip <= 0:
        return img
    L, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    L = cv2.createCLAHE(clip, (tiles, tiles)).apply(L)
    return cv2.cvtColor(cv2.merge([L, a, b]), cv2.COLOR_LAB2BGR)


def enhance(card, s=None):
    s = s or Settings()
    card = white_balance(card, s.wb, s.percentile)
    if s.flatten:
        card = flatten_light(card)
    return clahe(card, s.clip, s.tiles)


def process(photo, s=None, corners=None, card=True):
    """Photo -> (detection, flat card, corrected card)."""
    det = detect(photo, CornerConfig(min_area=0.08, card=card))
    if corners is not None:
        det.corners = order_corners(corners)
    if det.corners is None:
        return det, None, None
    flat, _ = rectify(photo, det.corners)
    if flat.shape[0] > flat.shape[1]:
        flat = cv2.rotate(flat, cv2.ROTATE_90_COUNTERCLOCKWISE)
    flat = cv2.resize(flat, SIZE, interpolation=cv2.INTER_CUBIC)
    return det, flat, enhance(flat, s)
