"""Comparison figures.   Usage:  python src/figures.py   (after train.py)"""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cnn

ROOT = cnn.ROOT
EXP, OUT = ROOT / "experiments", ROOT / "screenshots"
BLUE, ORANGE, INK = "#257de0", "#f47230", "#191919"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "text.color": INK})


def short(s):
    return s.replace("Two-spotted_spider_mite", "").replace("Tomato_Yellow_Leaf_Curl_Virus", "Yellow_Curl").replace("_", " ").strip()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    classes = json.loads((ROOT / "models" / "classes.json").read_text())
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fe", BLUE, "#0e3f7a"])
    fig, ax = plt.subplots(1, 2, figsize=(14, 6.4))
    for a, m in zip(ax, ("kNN", "CNN")):
        c = pd.read_csv(EXP / f"confusion_{m}.csv", index_col=0).to_numpy()
        a.imshow(c, cmap=cmap, vmin=0, vmax=40)
        for (i, j), v in np.ndenumerate(c):
            if v:
                a.text(j, i, v, ha="center", va="center", color="white" if v > 16 else INK)
        a.set_xticks(range(8), [short(x) for x in classes], rotation=40, ha="right")
        a.set_yticks(range(8), [short(x) for x in classes])
        a.set_title(f"{m}: {np.trace(c) / c.sum():.1%} of {c.sum()} test photos correct", loc="left")
        a.set_xlabel("Predicted"), a.set_ylabel("True")
        a.spines[:].set_visible(False), a.tick_params(length=0)
    save(fig, "confusion_matrices.png")

    k, c = pd.read_csv(EXP / "knn_validation.csv"), pd.read_csv(EXP / "cnn_validation.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for f, col in zip(("color", "texture", "color+texture"), (BLUE, ORANGE, "#00b894")):
        d = k[(k.features == f) & (k.metric == "manhattan")]
        ax[0].plot(d.k.astype(str), d.accuracy * 100, "-o", color=col, lw=2, ms=7, mec="white", label=f)
    ax[0].set(xlabel="Number of neighbours k", ylabel="Validation accuracy, %", ylim=(0, 100))
    ax[0].set_title("kNN features (Manhattan distance)", loc="left")
    for lr, col in zip((1e-4, 1e-3, 1e-2), (BLUE, ORANGE, "#00b894")):
        d = c[(c.learning_rate == lr) & (~c.flip)]
        ax[1].plot(d.dropout.astype(str), d.accuracy * 100, "-o", color=col, lw=2, ms=7, mec="white", label=f"learning rate {lr:g}")
    ax[1].set(xlabel="Dropout", ylabel="Validation accuracy, %", ylim=(80, 92))
    ax[1].set_title("CNN head without flips (axis starts at 80 %)", loc="left")
    for a in ax:
        a.legend(frameon=False), a.grid(axis="y", color="#eee")
    save(fig, "hyperparameters.png")

    r = pd.read_csv(EXP / "robustness.csv")
    fig, a = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(r))
    for off, col, color, name in ((-.19, "cnn_accuracy", BLUE, "CNN"), (.19, "knn_accuracy", ORANGE, "kNN")):
        a.barh(y + off, r[col] * 100, .34, color=color, label=name)
        for i, v in enumerate(r[col]):
            a.text(v * 100 + 1, i + off, f"{v:.0%}", va="center", fontsize=9)
    a.set_yticks(y, r.change), a.invert_yaxis(), a.set_xlim(0, 105)
    a.set_xlabel("Test accuracy, %"), a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.2, 0))
    a.set_title("Same test leaves, changed photo conditions", loc="left")
    save(fig, "robustness.png")

    p = pd.read_csv(EXP / "test_predictions.csv")
    good = p[p.cnn == p.label].sort_values("cnn_confidence", ascending=False).groupby("label").head(1).head(5)
    bad = p[p.cnn != p.label].sort_values("cnn_confidence", ascending=False).head(5)
    net, h = cnn.backbone(), np.load(ROOT / "models" / "head.npz")
    fig, ax = plt.subplots(4, 5, figsize=(14, 11.8))
    for col0, d in ((0, good), (2, bad)):
        for j, t in enumerate(d.itertuples()):
            im = cv2.resize(cv2.imread(str(ROOT / "dataset" / "PlantVillage" / t.path)), (224, 224))
            m = cnn.activation_map(cnn.feature_maps(net, [im])[0], h["W"], classes.index(t.cnn))
            heat = cv2.applyColorMap((cv2.resize(m, (224, 224), interpolation=cv2.INTER_CUBIC).clip(0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            for row, i in ((col0, im), (col0 + 1, cv2.addWeighted(im, .55, heat, .45, 0))):
                ax[row, j].imshow(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)), ax[row, j].axis("off")
            ax[col0, j].set_title(f"{'Correct' if col0 == 0 else 'WRONG'} ({t.cnn_confidence:.0%})\npredicted {short(t.cnn)}\ntrue {short(t.label)}", fontsize=9)
    save(fig, "activation_maps.jpg")


if __name__ == "__main__":
    main()
