"""Run with:  streamlit run app.py   (downloads the 17 MB backbone on first use)"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import cnn  # noqa: E402

st.set_page_config(page_title="Tomato leaf diseases", layout="wide")
st.title("Tomato leaf-disease classifier")
st.caption("Student project. Trained on single leaves on a plain background. Not a replacement for an agronomist.")


@st.cache_resource
def model():
    h = np.load(ROOT / "models" / "head.npz")
    return cnn.backbone(), h["W"], h["bias"], json.loads((ROOT / "models" / "classes.json").read_text())


up = st.file_uploader("Photo of one tomato leaf", type=["jpg", "jpeg", "png"])
if up:
    img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    net, W, bias, classes = model()
    maps = cnn.feature_maps(net, [img])[0]
    z = maps.mean((0, 1)) @ W + bias
    p = np.exp(z - z.max())
    p /= p.sum()
    top = int(p.argmax())
    if p[top] < 0.6:
        st.warning("Low confidence. Try a sharper photo of a single leaf on a plain background.")
    a, b, c = st.columns(3)
    a.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Photo")
    heat = cv2.resize(cnn.activation_map(maps, W, top), img.shape[1::-1], interpolation=cv2.INTER_CUBIC).clip(0, 1)
    over = cv2.addWeighted(img, .55, cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), .45, 0)
    b.image(cv2.cvtColor(over, cv2.COLOR_BGR2RGB), caption="Bright areas influenced the answer most")
    c.metric("Prediction", classes[top].replace("_", " "), f"{p[top]:.0%} confidence", delta_color="off")
    for i in np.argsort(-p)[:4]:
        c.progress(float(p[i]), f"{classes[i].replace('_', ' ')}: {p[i]:.0%}")
