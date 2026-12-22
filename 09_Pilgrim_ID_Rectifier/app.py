"""Run with:  streamlit run app.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from corners import draw_corners                 # noqa: E402
from enhance import Settings, process            # noqa: E402

st.set_page_config(page_title="Card rectifier", layout="wide")
st.title("Pilgrim ID and luggage-tag rectifier")
best = Settings()
with st.sidebar:
    up = st.file_uploader("Photo of a card", type=["jpg", "jpeg", "png"])
    sample = st.selectbox("or a sample", sorted((ROOT / "dataset" / "photos").glob("*.jpg")), format_func=lambda p: p.stem)
    layout = st.checkbox("Card uses the project layout", True, help="Turn off for a real card with a different design")
    wb = st.selectbox("White balance", ["white_patch", "gray_world", "none"])
    flat_on = st.checkbox("Remove shadows", True)
    clip = st.slider("CLAHE clip limit", 0.0, 8.0, best.clip, 0.5)
    tiles = st.slider("CLAHE tiles", 2, 16, best.tiles)
img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR) if up else cv2.imread(str(sample))
det, flat, out = process(img, Settings(wb, best.percentile, flat_on, clip, tiles), card=layout)
if out is None:
    st.error("No card found. Try a photo with more contrast between card and background.")
    st.stop()
if det.warnings:
    st.warning(". ".join(det.warnings) + ".")
for col, (name, i) in zip(st.columns(3), [("Photo", draw_corners(img, det.corners)), ("Rectified", flat), ("Corrected", out)]):
    col.image(cv2.cvtColor(i, cv2.COLOR_BGR2RGB), caption=name)
st.download_button("Download corrected card", cv2.imencode(".png", out)[1].tobytes(), "card.png", "image/png")
