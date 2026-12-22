"""Run with:  streamlit run app.py"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from lanes import LaneTracker, Settings, draw   # noqa: E402

st.set_page_config(page_title="Lane detector", layout="wide")
st.title("Lane detector")
b = Settings()
with st.sidebar:
    up = st.file_uploader("Dashcam video", type=["mp4", "avi", "mov"])
    clip = st.selectbox("or a sample", sorted((ROOT / "dataset" / "videos").glob("*.mp4")), format_func=lambda p: p.stem)
    paint = st.checkbox("Paint channel (white and yellow)", True)
    dark = st.slider("Simulated darkness", 0.1, 1.0, 1.0)
    low, high = st.slider("Canny thresholds", 5, 300, (b.canny_low, b.canny_high))
    votes = st.slider("Hough votes", 5, 120, b.votes)
    alpha = st.slider("Smoothing alpha (1 = off)", 0.05, 1.0, b.alpha)
    limit = st.slider("Departure limit (m)", 0.1, 1.0, 0.4)
path = clip
if up:
    f = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
    f.write(up.getvalue())
    f.close()
    path = f.name
cap = cv2.VideoCapture(str(path))
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
pos = st.slider("Frame", 0, max(n - 1, 1), min(110, n - 1))
start = max(pos - 15, 0)                               # a short run-up for the smoothing
cap.set(cv2.CAP_PROP_POS_FRAMES, start)
t, r = LaneTracker(Settings(paint=paint, canny_low=low, canny_high=high, votes=votes, alpha=alpha)), None
for _ in range(start, pos + 1):
    ok, frame = cap.read()
    if ok:
        r = t.update((frame * dark).astype(np.uint8))
if r is None:
    st.error("This video could not be read.")
    st.stop()
st.image(cv2.cvtColor(draw(r, limit), cv2.COLOR_BGR2RGB))
for c, (name, i) in zip(st.columns(3), (("Input to Canny", r["base"]), ("Edges", r["edges"]), ("Edges in the trapezoid", r["masked"]))):
    c.image(i, caption=name)
