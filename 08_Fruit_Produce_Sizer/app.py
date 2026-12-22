"""Run with:  streamlit run app.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from calibrate import load_camera                  # noqa: E402
from sizer import Settings, draw, measure          # noqa: E402

st.set_page_config(page_title="Produce sizer", layout="wide")
st.title("Fruit and produce sizer")
K, dist = load_camera()
b = Settings()
with st.sidebar:
    up = st.file_uploader("Photo with a white bank-size card", type=["jpg", "jpeg", "png"])
    st.caption("Use the calibrated camera (camera.json) at the same resolution.")
    sample = st.selectbox("or a sample", sorted((ROOT / "dataset" / "photos").glob("test*.jpg")), format_func=lambda p: p.stem)
    seg = st.selectbox("Segmentation", ["color_otsu", "grabcut", "gray_otsu"])
    lw = st.slider("Brightness weight", 0.0, 1.0, b.light_weight, 0.1)
    size = st.selectbox("Size model", ["ellipsoid", "sphere", "plane"])
    limit = st.slider("Small / large limit (width, mm)", 20, 100, 60)
img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR) if up else cv2.imread(str(sample))
items, d = measure(img, K, dist, Settings(segment=seg, light_weight=lw, size=size))
if items is None:
    st.error("No reference card found. Put a white bank-size card (85.6 x 54 mm) next to the produce.")
    st.stop()
x, y = st.columns(2)
x.image(cv2.cvtColor(draw(d, items), cv2.COLOR_BGR2RGB), caption="Measured")
y.image(d["mask"] * 255, caption="Segmentation")
st.table([{"Length (mm)": f"{i['length']:.1f}", "Width (mm)": f"{i['width']:.1f}", "Grade": "large" if i["width"] >= limit else "small",
           "Colour stage (tomatoes only)": i["stage"]} for i in items])
