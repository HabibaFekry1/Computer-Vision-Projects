"""Transfer learning: frozen MobileNet backbone + a new classification head."""
import os
import urllib.request
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import cv2
import keras
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "models" / "mobilenet_1_0_224_tf_no_top.h5"
URL = "https://github.com/fchollet/deep-learning-models/releases/download/v0.6/" + WEIGHTS.name
SIZE = 224


def backbone():
    """MobileNet trained on ImageNet, without its last layer. Its weights stay frozen."""
    if not WEIGHTS.exists():
        WEIGHTS.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, WEIGHTS)
    net = keras.applications.MobileNet(input_shape=(SIZE, SIZE, 3), include_top=False, weights=str(WEIGHTS))
    net.trainable = False
    return net


def prepare(bgr):
    """Resize, convert to RGB and scale to [-1, 1] as MobileNet expects."""
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 127.5 - 1


def feature_maps(net, images, batch=32):
    """7 x 7 x 1024 maps for a list of BGR images."""
    return np.concatenate([net(np.stack([prepare(i) for i in images[k:k + batch]]), training=False).numpy()
                           for k in range(0, len(images), batch)])


def make_head(classes, dropout, lr):
    head = keras.Sequential([keras.Input((1024,)), keras.layers.Dropout(dropout),
                             keras.layers.Dense(classes, activation="softmax")])
    head.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return head


def activation_map(maps, weights, label):
    """Class activation map: which image regions raised the score of `label`.
    Exact for this network, because the head is linear on averaged features."""
    cam = np.maximum(maps @ weights[:, label], 0)
    return cam / (cam.max() + 1e-6)
