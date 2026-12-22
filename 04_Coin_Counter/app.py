"""Run with:  streamlit run app.py"""
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from coins import VALUE, Settings, count_coins, draw  # noqa: E402

st.set_page_config(page_title="Coin counter", layout="wide")
st.title("Egyptian coin counter")
b = Settings()
with st.sidebar:
    up = st.file_uploader("Photo with coins and a white bank-size card", type=["jpg", "jpeg", "png"])
    sample = st.selectbox("or a sample", sorted((ROOT / "dataset" / "photos").glob("test*.jpg")), format_func=lambda p: p.stem)
    blur = st.slider("Gaussian kernel", 3, 31, b.blur, 2)
    p1 = st.slider("Canny threshold (param1)", 40, 300, b.param1, 10)
    p2 = st.slider("Votes needed (param2)", 10, 100, int(b.param2))
    refine = st.checkbox("Refine diameter", True)
    color = st.checkbox("Use metal colour", True)
img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR) if up else cv2.imread(str(sample))
coins, total, d = count_coins(img, Settings(blur=blur, param1=p1, param2=p2, refine=refine, color=color))
if coins is None:
    st.error("No reference card found. Put a white bank-size card (85.6 x 54 mm) next to the coins.")
    st.stop()
x, y = st.columns(2)
x.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Photo")
y.image(cv2.cvtColor(draw(d["view"], coins), cv2.COLOR_BGR2RGB), caption="Corrected overhead view")
st.metric("Total value", f"{total:.2f} EGP", f"{len(coins)} coins", delta_color="off")
n = Counter(c["coin"] for c in coins)
st.table([{"Coin": k, "Count": n[k], "Value (EGP)": f"{n[k] * v:.2f}"} for k, v in VALUE.items()])
if any(c["confidence"] < .9 for c in coins):
    st.warning("Coins marked with ? are uncertain. Please check them.")
