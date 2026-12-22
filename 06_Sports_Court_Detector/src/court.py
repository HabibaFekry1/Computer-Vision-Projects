"""Basketball court template (FIBA, 28 x 15 m) used for matching and for the top view.

Origin: far left corner as seen by the camera. x runs to the right along the 28 m
sideline, y runs along the 15 m baseline towards the camera.
"""
import cv2
import numpy as np

L, B = 28.0, 15.0
# straight lines: (x1, y1, x2, y2) in metres
LINES = np.float32([
    (0, 0, L, 0), (0, B, L, B),                                    # sidelines
    (0, 0, 0, B), (L, 0, L, B), (L / 2, 0, L / 2, B),              # baselines, centre line
    (0, 5.05, 5.8, 5.05), (0, 9.95, 5.8, 9.95), (5.8, 5.05, 5.8, 9.95),            # left key
    (L, 5.05, L - 5.8, 5.05), (L, 9.95, L - 5.8, 9.95), (L - 5.8, 5.05, L - 5.8, 9.95),
    (0, .9, 2.99, .9), (0, B - .9, 2.99, B - .9), (L, .9, L - 2.99, .9), (L, B - .9, L - 2.99, B - .9)])   # three-point corners
CIRCLES = [((L / 2, B / 2), 1.8, 0, 360), ((5.8, B / 2), 1.8, -90, 90), ((L - 5.8, B / 2), 1.8, 90, 270),
           ((1.575, B / 2), 6.75, -77.9, 77.9), ((L - 1.575, B / 2), 6.75, 102.1, 257.9)]
X_LINES = (0.0, 5.8, 14.0, 22.2, 28.0)                             # positions of lines across the court
Y_LINES = (0.0, 5.05, 9.95, 15.0)                                  # positions of lines along the court


def outline_points(step=0.25, curves=True):
    """Points on all court markings, in metres."""
    pts = []
    for x1, y1, x2, y2 in LINES:
        n = max(int(np.hypot(x2 - x1, y2 - y1) / step), 2)
        t = np.linspace(0, 1, n)[:, None]
        pts.append(np.float32([x1, y1]) * (1 - t) + np.float32([x2, y2]) * t)
    if curves:
        for (cx, cy), r, a, b in CIRCLES:
            t = np.radians(np.linspace(a, b, max(int(abs(np.radians(b - a)) * r / step), 8)))
            pts.append(np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1))
    return np.vstack(pts).astype(np.float32)


def draw_court(scale=40, margin=1.5, floor=(120, 175, 215), key=(150, 110, 60), line=(255, 255, 255), width=0.05):
    """Top-down drawing. Returns the image and the matrix from metres to pixels."""
    M = np.array([[scale, 0, margin * scale], [0, scale, margin * scale], [0, 0, 1.0]])
    img = np.full((int((B + 2 * margin) * scale), int((L + 2 * margin) * scale), 3), floor, np.uint8)

    def p(x, y):
        return int(round((x + margin) * scale)), int(round((y + margin) * scale))

    for x0 in (0, L - 5.8):
        cv2.rectangle(img, p(x0, 5.05), p(x0 + 5.8, 9.95), key, -1)
    w = max(int(round(width * scale)), 1)
    for a, b, c, d in LINES:
        cv2.line(img, p(a, b), p(c, d), line, w, cv2.LINE_AA)
    for (cx, cy), r, a, b in CIRCLES:
        cv2.ellipse(img, p(cx, cy), (int(r * scale),) * 2, 0, a, b, line, w, cv2.LINE_AA)
    return img, M


def project(H, pts):
    return cv2.perspectiveTransform(np.float32(pts).reshape(1, -1, 2), np.float64(H))[0]
