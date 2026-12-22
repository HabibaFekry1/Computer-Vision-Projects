"""Interactive scanner.   Run with:  streamlit run app.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from scan import has_ocr, page_pdf                                   # noqa: E402
from scanner import Config, clean_scan, detect, draw_corners, rectify  # noqa: E402

st.set_page_config(page_title="Document scanner", layout="wide")
st.title("Document & ID scanner")

best = Config()
with st.sidebar:
    st.header("Photo")
    upload = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
    samples = sorted((ROOT / "dataset" / "original").glob("*.jpg"))
    sample = st.selectbox("or use one of the project photos", samples, format_func=lambda p: p.stem)
    st.header("Parameters")
    method = st.selectbox("Corner detector", ["auto", "contour", "hough"])
    blur = st.slider("Gaussian kernel", 3, 15, best.blur, 2)
    low, high = st.slider("Canny thresholds (low, high)", 5, 300, (best.canny_low, best.canny_high))
    eps = st.slider("Contour epsilon (% of perimeter)", 0.5, 8.0, best.epsilon * 100, 0.5)
    area = st.slider("Minimum page area (% of photo)", 5, 60, int(best.min_area * 100), 5)
    block = st.slider("Threshold block size", 11, 101, best.block_size, 2)
    C = st.slider("Threshold constant C", 0, 30, best.C)

if upload:
    image = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("This file could not be read as an image.")
        st.stop()
else:
    image = cv2.imread(str(sample))
cfg = Config(blur=blur, canny_low=low, canny_high=high, epsilon=eps / 100,
             min_area=area / 100, block_size=block, C=C, method=method)
det = detect(image, cfg)
h, w = image.shape[:2]


def rgb(img):
    """Smaller RGB copy, so the page stays fast."""
    s = min(1, 1100 / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


a, b = st.columns([1, 3])
a.metric("Confidence", f"{det.confidence:.0%}", help="Evidence that all four sides are real page borders")
if det.warnings:
    b.warning(". ".join(det.warnings) + ".")
else:
    b.success(f"Page found with the {det.method} detector.")

corners = det.corners
manual = st.toggle("Correct the corners by hand", value=corners is None)
if manual:
    start = corners if corners is not None else np.float32([[.1 * w, .1 * h], [.9 * w, .1 * h], [.9 * w, .9 * h], [.1 * w, .9 * h]])
    picked = []
    for col, name, (x, y) in zip(st.columns(4), ("Top left", "Top right", "Bottom right", "Bottom left"), start):
        px = col.slider(f"{name}: x %", 0.0, 100.0, float(x / w * 100), 0.2)
        py = col.slider(f"{name}: y %", 0.0, 100.0, float(y / h * 100), 0.2)
        picked.append((px / 100 * (w - 1), py / 100 * (h - 1)))
    corners = np.float32(picked)
    if not cv2.isContourConvex(corners.reshape(-1, 1, 2)):
        st.error("These corners cross each other. Move them so they form a simple four-sided shape.")
        st.stop()

page, _ = rectify(image, corners)
clean = clean_scan(page, cfg)

steps = [("1. Blurred gray", det.blurred), ("2. Canny edges", det.edges),
         ("3. Corners", draw_corners(image, corners)), ("4. Flat page", page), ("5. Clean scan", clean)]
for col, (name, img) in zip(st.columns(5), steps):
    col.markdown(f"**{name}**")
    col.image(rgb(img))

st.subheader("Before and after")
left, right = st.columns(2)
left.image(rgb(image), caption="Photo")
right.image(rgb(clean), caption="Scan")
x, y, _ = st.columns([1, 1, 3])
x.download_button("Download PNG", cv2.imencode(".png", clean)[1].tobytes(), "scan.png", "image/png")
if y.button("Prepare PDF"):
    st.download_button("Download " + ("searchable PDF" if has_ocr() else "PDF"), page_pdf(clean), "scan.pdf", "application/pdf")
