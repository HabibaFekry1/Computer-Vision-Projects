"""Generate fictional ID cards and luggage tags under harsh lighting.

All names, numbers and barcodes are invented. The images are simulated, so the
true corners, the true text and the evenly lit card are all known exactly.
Usage:  python src/make_dataset.py
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib

ROOT = Path(__file__).resolve().parent.parent
FONTS = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
W, H = 1000, 630                                 # ID-1 card proportions
FIELDS = {"name": (330, 170, 960, 240), "number": (330, 270, 960, 340), "group": (330, 370, 640, 440),
          "gate": (720, 370, 960, 440), "hotel": (330, 470, 960, 540)}
PEOPLE = [("id", "SAMIR TESTONI", "PX 4820 1937", "G-117", "B12", "HOTEL ALPHA 604"),
          ("tag", "LAYLA EXAMPLE", "LT 7093 5512", "G-042", "C07", "TOWER DELTA 218"),
          ("id", "OMAR SPECIMEN", "PX 1564 8820", "G-309", "A03", "HOTEL OMEGA 951"),
          ("tag", "NADIA SAMPLE", "LT 2281 4406", "G-275", "D15", "HOTEL SIGMA 337"),
          ("id", "YOUSSEF DEMO", "PX 9037 6148", "G-186", "B09", "TOWER GAMMA 412"),
          ("tag", "MARIAM MOCKUP", "LT 5519 0732", "G-064", "A11", "HOTEL ZETA 780")]
LIGHTS = ("even", "shadow", "warm", "mixed")


def font(size, bold=True):
    return ImageFont.truetype(str(FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def draw_card(kind, *values):
    """Evenly lit card as BGR image."""
    color = (20, 110, 85) if kind == "id" else (150, 75, 25)
    img = Image.new("RGB", (W, H), (246, 245, 240))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 110), fill=color)
    d.text((40, 30), "PILGRIM CARD - FICTIONAL" if kind == "id" else "LUGGAGE TAG - FICTIONAL", font=font(44), fill="white")
    if kind == "id":
        d.rectangle((50, 170, 280, 470), fill=(205, 212, 210))
        d.ellipse((115, 215, 215, 325), fill=(140, 150, 150))
        d.pieslice((75, 340, 255, 600), 180, 360, fill=(140, 150, 150))
        d.rectangle((50, 470, 280, 500), fill=(246, 245, 240))
    else:
        rng = np.random.default_rng(sum(map(ord, values[1])))
        x = 60
        while x < 270:
            w = int(rng.integers(3, 12))
            d.rectangle((x, 170, x + w, 540), fill=(30, 30, 30))
            x += w + int(rng.integers(4, 10))
    for (name, box), text in zip(FIELDS.items(), values):
        d.text((box[0], box[1] - 26), name.upper(), font=font(20, False), fill=(110, 110, 110))
        d.text((box[0], box[1] + 6), text, font=font(46), fill=(35, 35, 40))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def background(name, w, h):
    """Mirror-tile a crop of one of my own photos (fabric or desk)."""
    t = cv2.imread(str(ROOT / "dataset" / "backgrounds" / f"{name}.jpg"))
    t = np.vstack([np.hstack([t, t[:, ::-1]]), np.hstack([t[::-1], t[::-1, ::-1]])])
    reps = (h // t.shape[0] + 1, w // t.shape[1] + 1, 1)
    return np.tile(t, reps)[:h, :w]


def light(img, kind, rng):
    """Apply harsh outdoor lighting in linear light."""
    h, w = img.shape[:2]
    lin = (img / 255.0) ** 2.2
    gain = np.ones((h, w, 3))
    if kind in ("shadow", "mixed"):               # hard shadow edge across the card
        a = rng.uniform(-.5, .5)
        yy, xx = np.mgrid[0:h, 0:w]
        side = (xx - w * rng.uniform(.4, .6)) + a * (yy - h / 2)
        mask = 1 / (1 + np.exp(-side / 6))
        # shade is lit by the blue sky, so it is darker and bluer
        gain *= 1 - mask[..., None] * (1 - np.array([.16, .11, .08]))
    if kind in ("warm", "mixed"):                 # low sun: strong orange cast
        gain *= np.array([.42, .80, 1.15])
    if kind == "mixed":                           # weak glare spot
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w * rng.uniform(.3, .45), h * rng.uniform(.4, .6)
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (w * .10) ** 2))
        lin = lin * gain + .30 * g[..., None]
        gain = 1
    lin = lin * gain + rng.normal(0, .004, img.shape)
    return (lin.clip(0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def main():
    rng = np.random.default_rng(909)
    out = ROOT / "dataset" / "photos"
    ref = ROOT / "dataset" / "reference"
    out.mkdir(parents=True, exist_ok=True), ref.mkdir(exist_ok=True)
    rows, text = [], {}
    for i, person in enumerate(PEOPLE):
        card = draw_card(*person)
        cid = f"card{i + 1}"
        cv2.imwrite(str(ref / f"{cid}.png"), card)
        text[cid] = dict(zip(FIELDS, person[1:]))
        for kind in LIGHTS:
            w, h = 1400, 1050
            base = np.float32([[230, 230], [1170, 230], [1170, 822], [230, 822]])
            c = base + rng.uniform(-90, 90, (4, 2)).astype(np.float32)
            M = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]), c)
            scene = background(("fabric", "desk")[i % 2], w, h)
            mask = cv2.warpPerspective(np.full((H, W), 255, np.uint8), M, (w, h), flags=cv2.INTER_AREA)
            warped = cv2.warpPerspective(card, M, (w, h), flags=cv2.INTER_AREA)
            m = mask[..., None] / 255.0
            photo = light(cv2.GaussianBlur((warped * m + scene * (1 - m)).astype(np.uint8), (0, 0), .8), kind, rng)
            name = f"{cid}_{kind}.jpg"
            cv2.imwrite(str(out / name), photo, [cv2.IMWRITE_JPEG_QUALITY, 90])
            rows.append([name, cid, kind, "tune" if i < 3 else "test", *np.round(c.ravel(), 1)])
    with open(ROOT / "dataset" / "ground_truth.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow("image,card,light,split,tl_x,tl_y,tr_x,tr_y,br_x,br_y,bl_x,bl_y".split(","))
        wr.writerows(rows)
    (ROOT / "dataset" / "text.json").write_text(json.dumps(text, indent=1))
    print(len(rows), "images written")


if __name__ == "__main__":
    main()
