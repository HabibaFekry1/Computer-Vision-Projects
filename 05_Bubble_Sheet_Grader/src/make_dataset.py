"""Simulate a class of 24 students: filled sheets photographed by phone.

    python src/make_dataset.py
"""
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageDraw

from template import DIGITS, H, OPTIONS, QUESTIONS, R, ROOT, W, answer_bubble, draw_sheet, font, id_bubble

STYLES = ("pen", "pencil", "partial", "mixed")
LIGHTS = ("flat", "tilted", "shadow", "dark")
NAMES = "Ali Hana Omar Salma Karim Nour Tarek Mona Youssef Dina Sherif Laila".split()


def mark(img, x, y, style, rng):
    """Draw one filled bubble in a given writing style."""
    layer = np.zeros(img.shape, np.uint8)
    x, y = x + rng.normal(0, 1.5), y + rng.normal(0, 1.5)
    if style == "partial":                         # scribble that leaves white gaps
        for k in np.linspace(-R + 3, R - 3, 6):
            half = np.sqrt(max(R * R - k * k, 0)) * rng.uniform(.75, 1.05)
            cv2.line(layer, (int(x - half), int(y + k)), (int(x + half), int(y + k + rng.normal(0, 2))), 255, 3, cv2.LINE_AA)
    elif style == "cross":
        r = R * .75
        for s in (1, -1):
            cv2.line(layer, (int(x - r), int(y - s * r)), (int(x + r), int(y + s * r)), 255, 4, cv2.LINE_AA)
    else:
        a, b = R * rng.uniform(.88, 1.08), R * rng.uniform(.85, 1.05)
        cv2.ellipse(layer, (int(x), int(y)), (int(a), int(b)), rng.uniform(0, 180), 0, 360, 255, -1, cv2.LINE_AA)
    dark = dict(pen=rng.uniform(.80, .95), pencil=rng.uniform(.45, .65), partial=rng.uniform(.7, .9),
                cross=.85, erased=rng.uniform(.10, .22))[style]
    grain = 1 + .15 * rng.normal(0, 1, img.shape) if style in ("pencil", "erased") else 1
    img *= 1 - np.clip(cv2.GaussianBlur(layer, (0, 0), .8) / 255 * dark * grain, 0, 1)


def photograph(sheet, light, rng, back):
    """Perspective, light and noise of a phone photo."""
    w, h = 1500, 2000
    t = {"flat": 25, "tilted": 150, "shadow": 60, "dark": 60}[light]
    base = np.float32([[130, 130], [w - 130, 130], [w - 130, h - 130], [130, h - 130]])
    c = base + rng.uniform(-25, 25, (4, 2)).astype(np.float32)
    if light == "tilted":
        c[0] += (t, t * .6)
        c[1] += (-t * rng.uniform(.4, 1), t * .3)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]), c)
    tile = cv2.imread(str(ROOT / "dataset" / "backgrounds" / f"{back}.jpg"))
    tile = np.vstack([tile, tile[::-1]])
    tile = np.hstack([tile, tile[:, ::-1]])
    scene = np.tile(tile, (h // tile.shape[0] + 1, w // tile.shape[1] + 1, 1))[:h, :w].astype(np.float32)
    a = cv2.warpPerspective(np.ones((H, W), np.float32), M, (w, h), flags=cv2.INTER_AREA)[..., None]
    page = cv2.warpPerspective(cv2.cvtColor(sheet.astype(np.float32), cv2.COLOR_GRAY2BGR), M, (w, h), flags=cv2.INTER_AREA)
    scene = scene * (1 - a) + page * a * np.float32([.93, .96, .97])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = 1 - .15 * xx / w
    if light == "shadow":
        s = (xx - w * rng.uniform(.35, .65)) + rng.uniform(-.5, .5) * (yy - h / 2)
        g = g * (1 - .6 / (1 + np.exp(-s / 25)))
    if light == "dark":
        g = g * .38
    scene = cv2.GaussianBlur(scene * g[..., None], (0, 0), 1.0) + rng.normal(0, 5, scene.shape)
    return scene.clip(0, 255).astype(np.uint8)


def main():
    rng = np.random.default_rng(505)
    out = ROOT / "dataset" / "photos"
    out.mkdir(parents=True, exist_ok=True)
    key = "".join(rng.choice(list(OPTIONS), QUESTIONS))
    hard = rng.uniform(-1.6, 1.4, QUESTIONS)        # question difficulty
    hard[17] = 2.6                                  # one question nobody understood
    rows = []
    for i in range(24):
        style, light, split = STYLES[i % 4], LIGHTS[(i // 4) % 4], "tune" if i < 8 else "test"
        sheet = draw_sheet()
        d = ImageDraw.Draw(sheet)
        d.text((270, 184), f"{NAMES[i % 12]} (fictional)", font=font(26), fill=60)
        number = "".join(str(v) for v in rng.integers(0, 10, DIGITS))
        img = np.array(sheet).astype(np.float64)
        pick = lambda: str(rng.choice(["pen", "pencil", "partial"])) if style == "mixed" else style     # noqa: E731
        for c, v in enumerate(number):
            mark(img, *id_bubble(c, int(v)), pick(), rng)
        ability, answers = rng.normal(.6, 1), []
        for q in range(QUESTIONS):
            right = rng.random() < 1 / (1 + np.exp(-(ability - hard[q])))
            o = OPTIONS.index(key[q]) if right else int(rng.choice([k for k in range(4) if OPTIONS[k] != key[q]]))
            other = int(rng.choice([k for k in range(4) if k != o]))
            u = rng.random()
            if u < .04:
                answers.append("-")                 # left blank
            elif u < .08:
                mark(img, *answer_bubble(q, o), pick(), rng), mark(img, *answer_bubble(q, other), pick(), rng)
                answers.append("*")                 # two answers
            else:
                if u < .13:                         # corrected answer: old mark erased
                    mark(img, *answer_bubble(q, other), "erased", rng)
                mark(img, *answer_bubble(q, o), "cross" if .13 <= u < .16 else pick(), rng)
                answers.append(OPTIONS[o])
        name = f"{split}_{i + 1:02d}_{style}_{light}.jpg"
        photo = photograph(img, light, rng, ("fabric", "desk")[i % 2])
        if i % 7 == 6:
            photo = cv2.rotate(photo, cv2.ROTATE_180)          # sheet photographed upside down
        cv2.imwrite(str(out / name), photo, [1, 85])
        rows.append([name, split, style, light, number, "".join(answers)])
    with open(ROOT / "dataset" / "ground_truth.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "style", "light", "student", "answers"])
        w.writerows(rows)
    (ROOT / "dataset" / "answer_key.txt").write_text(key + "\n")
    print(len(rows), "sheets written")


if __name__ == "__main__":
    main()
