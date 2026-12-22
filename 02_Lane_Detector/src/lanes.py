"""Classical, explainable lane detector.

gray -> blur -> Canny -> trapezoid mask -> HoughLinesP -> left/right by slope
-> one line per side -> smoothing over time -> lane-departure warning
"""
from dataclasses import dataclass

import cv2
import numpy as np

W, H = 960, 540                  # every frame is resized to this size
LANE_M = 3.7                     # assumed lane width in metres


@dataclass
class Settings:
    """Tuned values. See the experiments in the README."""
    paint: bool = True           # look for white and yellow paint before Canny
    blur: int = 5
    canny_low: int = 50
    canny_high: int = 150
    roi_top: float = 0.61        # upper edge of the trapezoid, fraction of the height
    votes: int = 60
    min_length: int = 20
    max_gap: int = 40
    slope: tuple = (0.45, 1.1)   # accepted |dy/dx|
    alpha: float = 0.25          # weight of the new frame (1 = no smoothing)
    hold: int = 12               # frames a side is remembered when nothing is found


def paint_channel(frame):
    """Gray image in which white and yellow paint is bright on dark or light roads.

    Yellow paint on concrete has almost the same gray value as the concrete, but its
    blue channel is much darker. White paint is brighter than its surroundings.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    yellow = cv2.subtract(lab[..., 2], np.full(lab.shape[:2], 138, np.uint8))
    light = lab[..., 0]
    white = cv2.morphologyEx(light, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (45, 1)))
    return cv2.max(cv2.convertScaleAbs(yellow, alpha=4), cv2.convertScaleAbs(white, alpha=2))


def trapezoid(s):
    return np.int32([[W * .06, H * .945], [W * .43, H * s.roi_top], [W * .57, H * s.roi_top], [W * .97, H * .945]])


def edges_of(frame, s):
    base = paint_channel(frame) if s.paint else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(base, (s.blur, s.blur), 0), s.canny_low, s.canny_high)
    mask = cv2.fillConvexPoly(np.zeros_like(e), trapezoid(s), 255)
    return base, e, cv2.bitwise_and(e, mask)


def split_sides(segments, s):
    """Slope sign separates left (rising to the right) from right (falling)."""
    left, right = [], []
    for x1, y1, x2, y2 in ([] if segments is None else np.asarray(segments).reshape(-1, 4)):
        if x1 == x2:
            continue
        m = (y2 - y1) / (x2 - x1)
        if s.slope[0] <= abs(m) <= s.slope[1]:
            mid = (x1 + x2) / 2
            if m < 0 and mid < W * .55:
                left.append((x1, y1, x2, y2))
            elif m > 0 and mid > W * .45:
                right.append((x1, y1, x2, y2))
    return left, right


def one_line(segments):
    """Combine segments to x = a*y + b, weighted by length, ignoring outliers.

    x is written as a function of y because the lines are steep."""
    if not segments:
        return None
    q = np.array(segments, float)
    length = np.hypot(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    y, x, w = q[:, [1, 3]].ravel(), q[:, [0, 2]].ravel(), np.repeat(length, 2)
    keep = np.ones(len(x), bool)
    line = None
    for _ in range(4):
        if np.ptp(y[keep]) < 12:
            break
        line = np.polyfit(y[keep], x[keep], 1, w=np.sqrt(w[keep]))
        err = abs(np.polyval(line, y) - x)
        keep = err <= max(2 * np.median(err[keep]), 6)
    return line


class LaneTracker:
    """Keeps the last lines, so gaps between dashes do not interrupt the result."""

    def __init__(self, settings=None):
        self.s = settings or Settings()
        self.lines, self.missing = [None, None], [0, 0]

    def update(self, frame):
        s = self.s
        frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA) if frame.shape[:2] != (H, W) else frame
        base, edges, masked = edges_of(frame, s)
        segments = cv2.HoughLinesP(masked, 1, np.pi / 180, s.votes, minLineLength=s.min_length, maxLineGap=s.max_gap)
        sides = split_sides(segments, s)
        for i, seg in enumerate(sides):
            new = one_line(seg)
            if new is None:
                self.missing[i] += 1
                if self.missing[i] > s.hold:
                    self.lines[i] = None
            else:
                old = self.lines[i]
                self.lines[i] = new if old is None else (1 - s.alpha) * old + s.alpha * new
                self.missing[i] = 0
        return dict(frame=frame, base=base, edges=edges, masked=masked, sides=sides, left=self.lines[0], right=self.lines[1],
                    offset=self.offset())

    def offset(self):
        """Distance of the car from the lane centre in metres (positive = right of centre).
        Assumes the camera is in the middle of the car and the lane is 3.7 m wide."""
        if self.lines[0] is None or self.lines[1] is None:
            return None
        a, b = (np.polyval(l, H * .93) for l in self.lines)
        return float((W / 2 - (a + b) / 2) / (b - a) * LANE_M) if b - a > 100 else None


def draw(r, limit=0.4):
    out, y0, y1 = r["frame"].copy(), int(H * .63), int(H * .945)
    pts = [[(int(np.polyval(l, y)), y) for y in (y1, y0)] if l is not None else None for l in (r["left"], r["right"])]
    off = r["offset"]
    alarm = off is not None and abs(off) > limit
    if pts[0] and pts[1]:
        layer = out.copy()
        cv2.fillConvexPoly(layer, np.int32([pts[0][0], pts[0][1], pts[1][1], pts[1][0]]), (60, 60, 230) if alarm else (90, 200, 60))
        out = cv2.addWeighted(layer, .3, out, .7, 0)
    for p in pts:
        if p:
            cv2.line(out, *p, (0, 0, 255), 6, cv2.LINE_AA)
    text = "lane not complete" if off is None else f"{abs(off):.2f} m {'right' if off > 0 else 'left'} of centre" + ("  LANE DEPARTURE" if alarm else "")
    cv2.putText(out, text, (20, 40), 0, .9, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(out, text, (20, 40), 0, .9, (255, 255, 255), 2, cv2.LINE_AA)
    return out
