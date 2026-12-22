"""Run with:  streamlit run app.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from detector import Settings, detect, overlay, tactical, top_view   # noqa: E402

st.set_page_config(page_title="Court view", layout="wide")
st.title("Basketball court: top-down tactical view")
b = Settings()
with st.sidebar:
    up = st.file_uploader("Photo from a long side of the court", type=["jpg", "jpeg", "png"])
    sample = st.selectbox("or a sample", sorted((ROOT / "dataset" / "photos").glob("test*.jpg")), format_func=lambda p: p.stem)
    white = st.slider("White threshold", 3, 40, b.white)
    size = st.slider("Top-hat size", 5, 35, b.tophat, 2)
    votes = st.slider("Hough votes", 10, 150, b.votes)
    n = st.number_input("Players to place", 0, 10, 2)
img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR) if up else cv2.imread(str(sample))
r = detect(img, Settings(white=white, tophat=size, votes=votes))
if r["H"] is None:
    st.error("No court found. At least two lines along and two lines across the court must be visible.")
    st.stop()
h, w = r["img"].shape[:2]
if r["confidence"] < .4:
    st.warning(f"Low confidence ({r['confidence']:.2f}). Check that the red lines match the court.")
pts = []
for i, c in enumerate(st.columns(max(n, 1))[:n]):
    pts.append((c.slider(f"Player {i + 1}: x", 0, w, int(w * (i + 1) / (n + 1))), c.slider(f"Player {i + 1}: y (feet)", 0, h, int(h * .55))))
view = overlay(r)
for i, p in enumerate(pts):
    cv2.circle(view, p, 12, (40, 40, 220), -1, cv2.LINE_AA)
    cv2.putText(view, str(i + 1), (p[0] - 6, p[1] + 6), 0, .55, (255, 255, 255), 2, cv2.LINE_AA)
drawing, metres = tactical(r["H"], np.float32(pts).reshape(-1, 2))
x, y = st.columns(2)
x.image(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), caption="Photo with fitted court")
y.image(cv2.cvtColor(drawing, cv2.COLOR_BGR2RGB), caption="Tactical view")
x.image(r["mask"], caption="White lines")
y.image(cv2.cvtColor(top_view(r["img"], r["H"]), cv2.COLOR_BGR2RGB), caption="Photo from above")
if pts:
    st.table([{"Player": i + 1, "Along the court (m)": f"{a:.1f}", "Across (m)": f"{c:.1f}"} for i, (a, c) in enumerate(metres)])
