"""A small image signal processor (ISP), written step by step.

RAW mosaic -> black level -> demosaic -> white balance -> gamma -> 8-bit image

The order follows the CSE381 Lab 9 pipeline named in the project catalog.
All stages work on linear light, 0 to 1; only gamma leaves linear light.
"""
from dataclasses import dataclass

import cv2
import numpy as np

BLACK, WHITE = 64, 1023                        # 10-bit sensor


@dataclass
class Settings:
    """Tuned values. See the experiments in the README."""
    black: float = BLACK
    demosaic: str = "malvar"                   # nearest, bilinear or malvar
    wb: str = "shades_of_gray"                 # none, gray_world, white_patch, shades_of_gray, camera
    p: float = 6                               # norm used by shades_of_gray
    gamma: float = 2.2
    wb_first: bool = False                     # white balance on the mosaic, before demosaicing


def bayer_masks(shape):
    """RGGB pattern: which pixels measured red, green and blue."""
    r, g, b = (np.zeros(shape, np.float32) for _ in range(3))
    r[0::2, 0::2] = g[0::2, 1::2] = g[1::2, 0::2] = b[1::2, 1::2] = 1
    return r, g, b


def black_level(raw, black=BLACK):
    """Remove the constant value that the sensor reports in complete darkness."""
    return np.clip((raw.astype(np.float32) - black) / (WHITE - black), 0, 1)


def demosaic(x, method="malvar"):
    """Fill in the two colours that each pixel did not measure. Returns RGB."""
    r, g, b = bayer_masks(x.shape)
    if method == "nearest":                    # copy colours inside each 2 x 2 block
        R, G, B = x[0::2, 0::2], (x[0::2, 1::2] + x[1::2, 0::2]) / 2, x[1::2, 1::2]
        return np.stack([np.kron(c, np.ones((2, 2), np.float32)) for c in (R, G, B)], -1)

    def f(img, k):
        return cv2.filter2D(img, -1, np.float32(k), borderType=cv2.BORDER_REFLECT_101)

    if method == "bilinear":                   # average of the measured neighbours
        kg = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4
        kc = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4
        return np.stack([f(x * r, kc), f(x * g, kg), f(x * b, kc)], -1)

    # Malvar, He and Cutler (2004): bilinear plus a correction from the colour that WAS
    # measured here. Edges appear in all colours at once, so its curvature is a good hint.
    g_rb = np.array([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]]) / 8
    row = np.array([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]]) / 8
    diag = np.array([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]]) / 8
    at_g, same_row, same_col, other = f(x, g_rb), f(x, row), f(x, row.T), f(x, diag)
    gr, gb = np.zeros_like(x), np.zeros_like(x)
    gr[0::2, 1::2] = 1                         # green pixels in red rows
    gb[1::2, 0::2] = 1                         # green pixels in blue rows
    G = x * g + at_g * (r + b)
    R = x * r + same_row * gr + same_col * gb + other * b
    B = x * b + same_row * gb + same_col * gr + other * r
    return np.clip(np.stack([R, G, B], -1), 0, 1)


def wb_gains(rgb, method="shades_of_gray", p=6, camera=None):
    """Channel gains (green = 1) that make the assumed neutral colour gray."""
    x = rgb.reshape(-1, 3)
    if method == "none":
        return np.ones(3)
    if method == "camera":
        return np.asarray(camera, float)
    ok = (x.max(axis=1) < .98)                 # clipped pixels have lost their colour
    x = x[ok] if ok.sum() > 100 else x
    if method == "gray_world":                 # the average colour is gray
        ref = x.mean(axis=0)
    elif method == "white_patch":              # the brightest values are white
        ref = np.percentile(x, 99, axis=0)
    else:                                      # in between: bright pixels count more
        ref = (x.astype(np.float64) ** p).mean(axis=0) ** (1 / p)
    return ref[1] / np.maximum(ref, 1e-6)


def white_balance(rgb, gains):
    return np.clip(rgb * np.float32(gains), 0, 1)


def gamma_encode(rgb, gamma=2.2):
    """Screens and eyes expect non-linear values; without this step images look too dark."""
    return np.clip(rgb, 0, 1) ** (1 / gamma)


def run(raw, s=None, camera=None):
    """Run the pipeline and keep every stage. Images are RGB, 0 to 1.

    With `wb_first` the "demosaic" stage already contains the balanced colours.
    """
    s = s or Settings()
    linear = black_level(raw, s.black)
    if s.wb_first:
        r, g, b = bayer_masks(linear.shape)
        gains = wb_gains(demosaic(linear, "nearest"), s.wb, s.p, camera)
        rgb = demosaic(linear * np.float32(r * gains[0] + g * gains[1] + b * gains[2]), s.demosaic)
        balanced = np.clip(rgb, 0, 1)
    else:
        rgb = demosaic(linear, s.demosaic)
        gains = wb_gains(rgb, s.wb, s.p, camera)
        balanced = white_balance(rgb, gains)
    return dict(raw=raw.astype(np.float32) / WHITE, black=linear, demosaic=rgb, wb=balanced, gamma=gamma_encode(balanced, s.gamma), gains=gains)


# ------------------------------------------------------------ simulated RAW
LIGHTS = {"daylight": (.50, 1.0, .62), "lamp": (.78, 1.0, .33), "shade": (.38, 1.0, .82)}      # sensor response to white, R G B


def simulate_raw(bgr, light="daylight", noise=1.0, seed=0):
    """Undo the ISP: 8-bit photo -> linear light -> sensor colours -> Bayer mosaic -> 10 bit.

    Returns the mosaic and the ideal white-balance gains for this light.
    """
    rng = np.random.default_rng(seed)
    rgb = (bgr[..., ::-1].astype(np.float32) / 255) ** 2.2
    sensor = rgb * np.float32(LIGHTS[light]) * .95
    r, g, b = bayer_masks(rgb.shape[:2])
    x = sensor[..., 0] * r + sensor[..., 1] * g + sensor[..., 2] * b
    if noise:
        x = x + rng.normal(0, 1, x.shape) * noise * np.sqrt(x * 1.2e-4 + 2e-6)          # photon and read noise
    raw = np.clip(np.rint(x * (WHITE - BLACK) + BLACK), 0, WHITE).astype(np.uint16)
    return raw, 1 / np.array(LIGHTS[light])


def to_8bit(rgb):
    return (np.clip(rgb, 0, 1)[..., ::-1] * 255 + .5).astype(np.uint8)
