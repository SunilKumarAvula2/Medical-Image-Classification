"""
train_mobilenet.py - transfer learning with MobileNetV2.

Instead of training a network from scratch, we reuse MobileNetV2 (already trained
on millions of general images) as a fixed feature extractor, and train only a small
classifier head on top. This usually beats a from-scratch CNN by a wide margin.

CPU-friendly trick: we run the frozen MobileNet base over every image ONCE to get
feature vectors, cache them, then train the tiny head on those features in seconds.
This avoids re-running the heavy base every epoch.

Run:  python train_mobilenet.py
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt

from config import (IMAGES_DIR, OUTPUTS_DIR, MODELS_DIR, IMG_SIZE,
                    NUM_CLASSES, SEED, BATCH_SIZE)
from preprocessing import preprocess_file

VARIANT = "rgb"     # same colour images as the baseline, for a fair comparison
EPOCHS  = 30        # head trains fast; early stopping ends it sooner

tf.random.set_seed(SEED)
np.random.seed(SEED)


def path_for(name):
    for ext in (".jpg", ".jpeg", ".png"):
        p = IMAGES_DIR / f"{name}{ext}"
        if p.exists():
            return p
    return None


def build_arrays(rows):
    X = np.zeros((len(rows), IMG_SIZE, IMG_SIZE, 3), dtype="uint8")
    y = np.zeros(len(rows), dtype="int64")
    k = 0
    for _, r in rows.iterrows():
        p = path_for(r["image"])
        if p is None:
            continue
        arr = preprocess_file(p, VARIANT)
        if arr is None:
            continue
        X[k] = (arr * 255).astype("uint8")
        y[k] = int(r["grade"])
        k += 1
    return X[:k], y[:k]


def load_images():
    """Reuse the cache the baseline created, or build it if missing."""
    cache = OUTPUTS_DIR / f"cache_{VARIANT}.npz"
    if cache.exists():
        print(f"Loading cached images from {cache.name} ...")
        d = np.load(cache)
        return d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    print("Pre-processing images (one-time)...")
    splits = pd.read_csv(OUTPUTS_DIR / "splits.csv")
    Xtr, ytr = build_arrays(splits[splits.split == "train"])
    Xva, yva = build_arrays(splits[splits.split == "val"])
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva)
    return Xtr, ytr, Xva, yva


def extract_features(base, X, chunk=256):
    """Run the frozen base over images in chunks (keeps memory low) -> feature vectors."""
    feats = []
    for i in range(0, len(X), chunk):
        batch = preprocess_input(X[i:i + chunk].astype("float32"))
        feats.append(base.predict(batch, batch_size=BATCH_SIZE, verbose=0))
        print(f"  features {min(i + chunk, len(X))}/{len(X)}")
    return np.concatenate(feats)


if __name__ == "__main__":
    Xtr, ytr, Xva, yva = load_images()
    print(f"\nImages: {len(Xtr):,} train, {len(Xva):,} val")

    # MobileNetV2 as a frozen feature extractor (global-average-pooled -> 1280 features)
    base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3),
                       include_top=False, weights="imagenet", pooling="avg")
    base.trainable = False

    # extract + cache features (the one-time slow step on CPU)
    fcache = OUTPUTS_DIR / "feat_mobilenet.npz"
    if fcache.exists():
        print(f"Loading cached features from {fcache.name} ...")
        d = np.load(fcache)
        Ftr, Fva = d["Ftr"], d["Fva"]
    else:
        print("Extracting MobileNet features (one-time; a few minutes on CPU)...")
        Ftr = extract_features(base, Xtr)
        Fva = extract_features(base, Xva)
        np.savez_compressed(fcache, Ftr=Ftr, Fva=Fva)
        print(f"Cached features to {fcache}")

    # small classifier head, trained on the features (fast)
    head = models.Sequential([
        layers.Input((Ftr.shape[1],)),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    head.compile(optimizer="adam",
                 loss="sparse_categorical_crossentropy",
                 metrics=["accuracy"])

    hist = head.fit(Ftr, ytr, validation_data=(Fva, yva),
                    epochs=EPOCHS, batch_size=BATCH_SIZE,
                    callbacks=[callbacks.EarlyStopping(monitor="val_accuracy",
                                                       patience=5, restore_best_weights=True)],
                    verbose=2)
    best_val = max(hist.history["val_accuracy"])
    print(f"\nBest validation accuracy: {best_val:.3f}")

    # assemble the full deployment model: raw image (0-255) -> prediction
    inp = layers.Input((IMG_SIZE, IMG_SIZE, 3))
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(inp)   # same as MobileNet preprocess_input
    x = base(x, training=False)
    out = head(x)
    full = models.Model(inp, out)
    full.save(MODELS_DIR / "mobilenet.keras")
    print(f"Full model saved to: {MODELS_DIR / 'mobilenet.keras'}")

    # training-curve figure
    plt.figure(figsize=(9, 4))
    plt.subplot(1, 2, 1)
    plt.plot(hist.history["accuracy"], label="train")
    plt.plot(hist.history["val_accuracy"], label="val")
    plt.title("MobileNet accuracy"); plt.xlabel("epoch"); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(hist.history["loss"], label="train")
    plt.plot(hist.history["val_loss"], label="val")
    plt.title("MobileNet loss"); plt.xlabel("epoch"); plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "mobilenet_history.png", dpi=120, bbox_inches="tight")
    print(f"Training curves saved to: {OUTPUTS_DIR / 'mobilenet_history.png'}")
    print("\nStep 6 done. Next: evaluate both models properly (Step 7).")