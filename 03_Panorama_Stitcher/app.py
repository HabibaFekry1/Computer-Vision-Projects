"""Run with:  streamlit run app.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from stitcher import Settings, stitch   # noqa: E402

st.set_page_config(page_title="Panorama stitcher", layout="wide")
st.title("Panorama stitcher")
b = Settings()
with st.sidebar:
    ups = st.file_uploader("Overlapping photos, any order", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    folders = [p for d in ("simulated", "opencv") for p in sorted((ROOT / "dataset" / d).glob("*")) if p.is_dir() and list(p.glob("*.jpg"))]
    sample = st.selectbox("or a sample series", folders, format_func=lambda p: p.name)
    det = st.selectbox("Detector", ["sift", "orb"])
    ratio = st.slider("Ratio test", 0.4, 0.99, b.ratio)
    ransac = st.slider("RANSAC threshold (px)", 0.5, 25.0, b.ransac)
    proj = st.selectbox("Projection", ["auto", "plane", "cylinder"])
    blend = st.selectbox("Blending", ["multiband", "feather", "none"])
    exp = st.checkbox("Exposure correction", True)
photos = [cv2.imdecode(np.frombuffer(u.getvalue(), np.uint8), cv2.IMREAD_COLOR) for u in ups] or [cv2.imread(str(f)) for f in sorted(sample.glob("*.jpg"))]
for i, (c, p) in enumerate(zip(st.columns(max(len(photos), 1)), photos)):
    c.image(cv2.cvtColor(cv2.resize(p, None, fx=300 / p.shape[1], fy=300 / p.shape[1], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB), caption=f"{i + 1}")
try:
    r = stitch(photos, Settings(detector=det, ratio=ratio, ransac=ransac, projection=proj, blend=blend, exposure=exp))
except ValueError as e:
    st.error(str(e))
    st.stop()
if len(r["used"]) < len(photos):
    st.warning("Not used, no overlap found: photo " + ", ".join(str(i + 1) for i in range(len(photos)) if i not in r["used"]))
full = st.toggle("Show uncropped panorama")
st.image(cv2.cvtColor(r["panorama" if full else "cropped"], cv2.COLOR_BGR2RGB), caption=f"Order {' - '.join(str(i + 1) for i in r['order'])}, projection: {r['projection']}")
st.dataframe([{"Photos": f"{i + 1} - {j + 1}", "Matches": p["matches"], "Inliers": p["inliers"], "Inlier ratio": f"{p['ratio']:.0%}", "Error (px)": f"{p['rmse']:.2f}"} for (i, j), p in r["pairs"].items()])
st.download_button("Download panorama", cv2.imencode(".jpg", r["cropped"])[1].tobytes(), "panorama.jpg", "image/jpeg")
