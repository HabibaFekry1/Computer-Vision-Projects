"""Run with:  streamlit run app.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from experiments import psnr, reference, ssim                       # noqa: E402
from isp import LIGHTS, Settings, bayer_masks, gamma_encode, run, simulate_raw, to_8bit   # noqa: E402

st.set_page_config(page_title="Build your own ISP", layout="wide")
st.title("From RAW sensor data to a photo")
b = Settings()
with st.sidebar:
    up = st.file_uploader("Your photo (turned into simulated RAW)", type=["jpg", "jpeg", "png"])
    sample = st.selectbox("or a sample", sorted((ROOT / "dataset" / "photos").glob("*.png")), format_func=lambda p: p.stem)
    st.header("Simulated sensor")
    light = st.selectbox("Light", list(LIGHTS))
    noise = st.slider("Noise", 0.0, 10.0, 1.0)
    st.header("ISP")
    black = st.slider("Black level", 0, 128, int(b.black))
    dem = st.selectbox("Demosaicing", ["malvar", "bilinear", "nearest"])
    wb = st.selectbox("White balance", ["shades_of_gray", "white_patch", "gray_world", "none", "camera"], help="camera = the true gains")
    first = st.checkbox("Balance before demosaicing", False)
    gamma = st.slider("Gamma", 1.0, 3.0, b.gamma, 0.1)
img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR) if up else cv2.imread(str(sample))
if img is None:
    st.error("This file could not be read as an image.")
    st.stop()
k = min(1, 1200 / max(img.shape[:2]))
img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
img = img[:img.shape[0] // 2 * 2, :img.shape[1] // 2 * 2]
raw, ideal = simulate_raw(img, light, noise)
r = run(raw, Settings(black=black, demosaic=dem, wb=wb, gamma=gamma, wb_first=first), ideal)
names = ["RAW mosaic", "Black level removed", "Demosaiced", "White balanced", "Gamma corrected"]
texts = ["Each pixel measured only red, green or blue.", "The sensor's dark offset is subtracted.", "The two missing colours of each pixel are filled in.",
         "The colour of the light is removed.", "Values are converted for screens and human vision."]
step = st.select_slider("Stage", names, value=names[-1])
i = names.index(step)
stage = [gamma_encode(r["raw"][..., None] * np.stack(bayer_masks(raw.shape), -1)), np.repeat(r["black"][..., None], 3, 2), r["demosaic"], r["wb"], r["gamma"]][i]
st.caption(texts[i])
a, c = st.columns(2)
a.image(cv2.cvtColor(to_8bit(stage), cv2.COLOR_BGR2RGB), caption=f"Stage {i + 1}: {step}")
ref = reference(img)
c.image(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB), caption="The original photo for comparison")
h, w = img.shape[:2]
zx, zy = st.slider("Zoom position x", 0, w - 80, w // 3), st.slider("Zoom position y", 0, h - 80, h // 3)
for col, im, t in zip(st.columns(2), (to_8bit(stage), ref), (step, "original")):
    z = cv2.resize(im[zy:zy + 80, zx:zx + 80], (480, 480), interpolation=cv2.INTER_NEAREST)
    col.image(cv2.cvtColor(z, cv2.COLOR_BGR2RGB), caption=f"Zoom: {t}")
out = to_8bit(r["gamma"])
x, y, z = st.columns(3)
x.metric("PSNR of the result", f"{psnr(out, ref):.1f} dB")
y.metric("SSIM of the result", f"{ssim(out, ref):.3f}")
z.metric("Gains R / G / B", " / ".join(f"{g:.2f}" for g in r["gains"]))
st.download_button("Download result", cv2.imencode(".png", out)[1].tobytes(), "isp_result.png", "image/png")
