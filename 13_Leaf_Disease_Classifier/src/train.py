"""Tune both approaches on validation data, then test each once.

    python src/train.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import cnn
from features import border_features, color_features, texture_features

ROOT = Path(__file__).resolve().parent.parent
EXP, MODELS = ROOT / "experiments", ROOT / "models"


def load():
    df = pd.read_csv(ROOT / "dataset" / "splits.csv", dtype=str)
    images = [cv2.imread(str(ROOT / "dataset" / "PlantVillage" / p)) for p in df.path]
    return df, images


def knn(X, y, tr, k, metric):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(k, metric=metric, weights="distance")).fit(X[tr], y[tr])


def scores(y, p):
    return dict(accuracy=accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"))


CHANGES = {
    "as photographed": lambda im: im,
    "darker (50 %)": lambda im: (im * .5).astype(np.uint8),
    "blurred": lambda im: cv2.GaussianBlur(im, (0, 0), 2),
    "warm light": lambda im: (im * np.array([.7, 1, 1.15])).clip(0, 255).astype(np.uint8),
    "rotated 90": lambda im: cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE),
}


def main():
    EXP.mkdir(exist_ok=True), MODELS.mkdir(exist_ok=True)
    df, images = load()
    classes = sorted(df.label.unique())
    y = df.label.map(classes.index).to_numpy()
    tr, va, te = (df.split == s for s in ("train", "val", "test"))
    tr, va, te = tr.to_numpy(), va.to_numpy(), te.to_numpy()
    assert not set(df[tr].label + df[tr].leaf) & set(df[te].label + df[te].leaf), "a leaf is in both train and test"

    # ---- classical baseline
    color = np.array([color_features(i) for i in images])
    texture = np.array([texture_features(i) for i in images])
    sets = {"color": color, "texture": texture, "color+texture": np.hstack([color, texture])}
    rows = []
    for name, X in sets.items():
        for metric in ("euclidean", "manhattan"):
            for k in (1, 3, 5, 7, 11, 21):
                rows.append(dict(features=name, metric=metric, k=k, **scores(y[va], knn(X, y, tr, k, metric).predict(X[va]))))
    grid = pd.DataFrame(rows)
    grid.round(4).to_csv(EXP / "knn_validation.csv", index=False)
    best = grid.sort_values("macro_f1", ascending=False).iloc[0]
    print(grid.sort_values("macro_f1", ascending=False).head(6))
    knn_model = knn(sets[best.features], y, tr, int(best.k), best.metric)

    B = np.array([border_features(i) for i in images])
    border = scores(y[te], knn(B, y, tr, 11, "euclidean").predict(B[te]))

    # ---- transfer learning
    net = cnn.backbone()
    F = cnn.feature_maps(net, images).mean(axis=(1, 2))
    flipped = cnn.feature_maps(net, [cv2.flip(im, 1) for im, t in zip(images, tr) if t]).mean(axis=(1, 2))
    rows, heads, curves = [], {}, {}
    for flip in (False, True):
        for lr in (1e-4, 1e-3, 1e-2):
            for drop in (0.0, 0.3, 0.5):
                cnn.keras.utils.set_random_seed(381)
                X = np.vstack([F[tr], flipped]) if flip else F[tr]
                Y = np.tile(y[tr], 2) if flip else y[tr]
                head = cnn.make_head(len(classes), drop, lr)
                stop = cnn.keras.callbacks.EarlyStopping("val_loss", patience=6, restore_best_weights=True)
                h = head.fit(X, Y, validation_data=(F[va], y[va]), epochs=60, batch_size=32, verbose=0, callbacks=[stop])
                key = (flip, lr, drop)
                heads[key], curves[key] = head, h.history
                rows.append(dict(flip=flip, learning_rate=lr, dropout=drop, epochs=len(h.history["loss"]),
                                 **scores(y[va], head.predict(F[va], verbose=0).argmax(1))))
    grid = pd.DataFrame(rows)
    grid.round(4).to_csv(EXP / "cnn_validation.csv", index=False)
    print(grid.sort_values("macro_f1", ascending=False).head(6))
    b = grid.sort_values("macro_f1", ascending=False).iloc[0]
    key = (bool(b.flip), float(b.learning_rate), float(b.dropout))
    head = heads[key]
    pd.DataFrame(curves[key]).round(4).to_csv(EXP / "cnn_curve.csv", index=False)
    W, bias = head.layers[-1].get_weights()
    np.savez(MODELS / "head.npz", W=W, bias=bias)
    (MODELS / "classes.json").write_text(json.dumps(classes, indent=1))

    # ---- one final test
    pk = knn_model.predict(sets[best.features][te])
    prob = head.predict(F[te], verbose=0)
    pc = prob.argmax(1)
    out = [dict(model="8 border pixels + kNN (bias check)", **border),
           dict(model="Color/texture + kNN", **scores(y[te], pk)),
           dict(model="MobileNet transfer learning", **scores(y[te], pc))]
    for r in out:
        r["test_images"] = int(te.sum())
    pd.DataFrame(out).round(4).to_csv(ROOT / "evaluation.csv", index=False)
    print(pd.DataFrame(out).round(4).to_string())
    per = []
    for name, p in (("kNN", pk), ("CNN", pc)):
        pr, rc, f1, n = precision_recall_fscore_support(y[te], p, labels=range(len(classes)), zero_division=0)
        per += [dict(model=name, label=c, precision=pr[i], recall=rc[i], f1=f1[i], images=n[i]) for i, c in enumerate(classes)]
        pd.DataFrame(confusion_matrix(y[te], p), index=classes, columns=classes).to_csv(EXP / f"confusion_{name}.csv")
    pd.DataFrame(per).round(4).to_csv(EXP / "per_class.csv", index=False)
    pd.DataFrame(dict(path=df.path[te], label=df.label[te], knn=[classes[i] for i in pk], cnn=[classes[i] for i in pc],
                      cnn_confidence=prob.max(1).round(4))).to_csv(EXP / "test_predictions.csv", index=False)

    # ---- robustness: change the test photos, keep the models
    rows, test = [], [im for im, t in zip(images, te) if t]
    for name, f in CHANGES.items():
        ims = [f(im) for im in test]
        c, t = np.array([color_features(i) for i in ims]), np.array([texture_features(i) for i in ims])
        X = {"color": c, "texture": t, "color+texture": np.hstack([c, t])}[best.features]
        P = head.predict(cnn.feature_maps(net, ims).mean(axis=(1, 2)), verbose=0).argmax(1)
        rows.append(dict(change=name, knn_accuracy=accuracy_score(y[te], knn_model.predict(X)), cnn_accuracy=accuracy_score(y[te], P)))
    r = pd.DataFrame(rows).round(4)
    r.to_csv(EXP / "robustness.csv", index=False)
    print(r.to_string())


if __name__ == "__main__":
    main()
