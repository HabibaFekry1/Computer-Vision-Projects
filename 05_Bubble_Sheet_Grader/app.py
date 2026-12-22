"""Run with:  streamlit run app.py"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from grade import item_analysis                      # noqa: E402
from grader import annotate, read_sheet              # noqa: E402
from template import OPTIONS, QUESTIONS              # noqa: E402

st.set_page_config(page_title="Bubble-sheet grader", layout="wide")
st.title("Bubble-sheet exam grader")
key = "".join(st.text_input("Answer key", (ROOT / "dataset" / "answer_key.txt").read_text().strip()).upper().split())
if len(key) != QUESTIONS or set(key) - set(OPTIONS):
    st.error(f"The key must have {QUESTIONS} letters from {OPTIONS}. It has {len(key)}.")
    st.stop()
ups = st.file_uploader("Photos of answer sheets", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
files = [(u.name, np.frombuffer(u.getvalue(), np.uint8)) for u in ups] or \
        [(p.name, np.fromfile(p, np.uint8)) for p in sorted((ROOT / "dataset" / "photos").glob("test*.jpg"))[:6]]
if not ups:
    st.caption("Showing six sample sheets.")
read = {n: read_sheet(cv2.imdecode(b, cv2.IMREAD_COLOR)) for n, b in files}
for n in [n for n, r in read.items() if r is None]:
    st.error(f"{n}: corner markers not found. All four corners must be visible.")
read = {n: r for n, r in read.items() if r}
if read:
    st.dataframe(pd.DataFrame([dict(File=n, Student=r["student"], Score=sum(a == k for a, k in zip(r["answers"], key)),
                                    Review=", ".join(f"Q{q}: {w}" for q, w in r["review"].items())) for n, r in read.items()]), hide_index=True)
    a, b = st.columns([2, 3])
    n = a.selectbox("Show sheet", list(read))
    a.image(cv2.cvtColor(annotate(read[n], key), cv2.COLOR_BGR2RGB))
    items = item_analysis(list(read.values()), key)
    b.subheader("Item analysis")
    b.bar_chart(items.set_index("question").facility)
    b.dataframe(items, hide_index=True)
    b.download_button("Download item analysis", items.to_csv(index=False), "item_analysis.csv", "text/csv")
