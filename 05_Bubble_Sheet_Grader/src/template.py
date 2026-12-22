"""The answer sheet: one description used for printing, simulating and grading.

    python src/template.py       writes template/answer_sheet.pdf and .png (A4)
"""
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
W, H = 1240, 1754                                   # A4 at 150 dpi
QUESTIONS, OPTIONS, DIGITS = 40, "ABCD", 6
R = 15                                              # bubble radius
MARK = 56                                           # size of the corner markers
MARKERS = np.float32([[80, 80], [W - 80, 80], [W - 80, H - 80], [80, H - 80]])   # centres: TL, TR, BR, BL


def answer_bubble(q, o):
    """Centre of option o (0-3) of question q (0-39)."""
    col, row = divmod(q, 20)
    return 270 + col * 500 + o * 74, 700 + row * 46


def id_bubble(d, v):
    """Centre of value v (0-9) in digit column d of the student number."""
    return 760 + d * 58, 262 + v * 36


def font(size, bold=False):
    p = Path(matplotlib.__file__).parent / "mpl-data/fonts/ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(p), size)


def draw_sheet():
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    for i, (x, y) in enumerate(MARKERS):
        m = MARK / 2
        d.rectangle((x - m, y - m, x + m, y + m), fill=0)
        if i == 0:                                  # hole in the top-left marker shows which way is up
            d.rectangle((x - 11, y - 11, x + 11, y + 11), fill=255)
    d.text((150, 60), "MULTIPLE-CHOICE ANSWER SHEET", font=font(34, True), fill=0)
    for i, t in enumerate(("Name", "Course", "Date")):
        d.text((150, 190 + i * 80), t, font=font(24), fill=0)
        d.line((260, 220 + i * 80, 640, 220 + i * 80), fill=0, width=2)
    for i, t in enumerate(("Fill one bubble completely per question.", "Use a dark pen or pencil.", "Erase mistakes fully.")):
        d.text((150, 470 + i * 34), t, font=font(20), fill=0)
    d.text((740, 170), "Student number", font=font(24), fill=0)
    small = font(16)
    for c in range(DIGITS):
        x, _ = id_bubble(c, 0)
        d.rectangle((x - 20, 206, x + 20, 240), outline=0, width=2)
        for v in range(10):
            x, y = id_bubble(c, v)
            r = R - 1
            d.ellipse((x - r, y - r, x + r, y + r), outline=110, width=2)
            d.text((x, y), str(v), font=small, fill=165, anchor="mm")
    for q in range(QUESTIONS):
        x, y = answer_bubble(q, 0)
        d.text((x - 50, y), str(q + 1), font=font(22, True), fill=0, anchor="rm")
        for o, letter in enumerate(OPTIONS):
            x, y = answer_bubble(q, o)
            d.ellipse((x - R, y - R, x + R, y + R), outline=90, width=2)
            d.text((x, y), letter, font=small, fill=165, anchor="mm")
    return img


if __name__ == "__main__":
    out = ROOT / "template"
    out.mkdir(exist_ok=True)
    draw_sheet().save(out / "answer_sheet.png", dpi=(150, 150))
    draw_sheet().save(out / "answer_sheet.pdf", resolution=150)
    print("Saved to", out)
