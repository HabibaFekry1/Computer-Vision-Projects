import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from features import border_features, color_features, texture_features  # noqa: E402


def test_no_leaf_is_shared_between_splits():
    d = pd.read_csv(ROOT / "dataset" / "splits.csv", dtype=str)
    assert (d.groupby(["label", "leaf"]).split.nunique() == 1).all()
    assert d.path.is_unique


def test_features_are_finite():
    im = np.random.default_rng(0).integers(0, 255, (256, 256, 3), np.uint8)
    for f in (color_features, texture_features, border_features):
        assert np.isfinite(f(im)).all()
