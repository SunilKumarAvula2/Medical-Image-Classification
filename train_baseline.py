"""
train_baseline.py - train a small baseline CNN on the balanced dataset.

This is the reference model: a simple convolutional network trained from scratch.
It is deliberately small so it trains in a reasonable time on a CPU. Later models
(MobileNet) are compared against it.

Speed notes for CPU:
  * Every image is pre-processed ONCE and cached to outputs/cache_<variant>.npz,
    so re-runs skip the slow image loading entirely.
  * The network is compact and training stops early once it stops improving.

Run:  python train_baseline.py
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import matplotlib.pyplot as plt

from config import (IMAGES_DIR, OUTPUTS_DIR, MODELS_DIR, IMG_SIZE,
                    NUM_CLASSES, SEED, BATCH_SIZE, GRADE_NAMES)
from preprocessing import preprocess_file

# ---------- settings you can change ----------
VARIANT = "rgb"     # the baseline uses plain colour images
EPOCHS  = 15        # early stopping usually ends before this
# --------------------------------------------

tf.random.set_seed(SEED)
np.random.seed(SEED)


def path_for(name):
    for ext in (".jpg", ".jpeg", ".png"):
        p = IMAGES_DIR / f"{name}{ext}"
        if p.exists():
            return p
    return None


def build_arrays(rows):
    """Load + pre-process every image in `rows` into a uint8 array (0-255) and label array."""
    X = np.zeros((len(rows), IMG_SIZE, IMG_SIZE, 3), dtype="uint8")
    y = np.zeros(len(rows), dtype="int64")
    k = 0
    for _, r in rows.iterrows():
        p = path_for(r["image"])
        if p is None:
            continue
        arr = preprocess_file(p, VARIANT)          # float [0,1]
        if arr is None:
            continue
        X[k] = (arr * 255).astype("uint8")         # store compactly as uint8
        y[k] = int(r["grade"])
        k += 1
    return X[:k], y[:k]


def load_data():
    """Load train/val arrays, using a cache so this only happens slowly once."""
    cache = OUTPUTS_DIR / f"cache_{VARIANT}.npz"
    if cache.exists():
        print(f"Loading cached images from {cache.name} ...")
        d = np.load(cache)
        return d["Xtr"], d["ytr"], d["Xva"], d["yva"]

    print("First run: pre-processing images (this is the slow part, done once)...")
    splits = pd.read_csv(OUTPUTS_DIR / "splits.csv")
    Xtr, ytr = build_arrays(splits[splits.split == "train"])
    Xva, yva = build_arrays(splits[splits.split == "val"])
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva)
    print(f"Cached preprocessed images to {cache} ({len(Xtr)} train, {len(Xva)} val).")
    return Xtr, ytr, Xva, yva


def build_model():
    """A small CNN with a rescaling layer (so it accepts uint8) and light augmentation."""
    return models.Sequential([
        layers.Input((IMG_SIZE, IMG_SIZE, 3)),
        layers.Rescaling(1.0 / 255),
        layers.RandomFlip("horizontal", seed=SEED),
        layers.Conv2D(16, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])


if __name__ == "__main__":
    Xtr, ytr, Xva, yva = load_data()
    print(f"\nTraining on {len(Xtr):,} images, validating on {len(Xva):,}.")

    model = build_model()
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    ckpt = MODELS_DIR / "baseline_cnn.keras"
    cbs = [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True),
    ]

    history = model.fit(Xtr, ytr, validation_data=(Xva, yva),
                        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cbs, verbose=2)

    best_val = max(history.history["val_accuracy"])
    print(f"\nBest validation accuracy: {best_val:.3f}")
    print(f"Model saved to: {ckpt}")

    # save a training-curve figure for the dissertation
    plt.figure(figsize=(9, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="val")
    plt.title("Accuracy"); plt.xlabel("epoch"); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.title("Loss"); plt.xlabel("epoch"); plt.legend()
    plt.tight_layout()
    fig_path = OUTPUTS_DIR / "baseline_history.png"
    plt.savefig(fig_path, dpi=120, bbox_inches="tight")
    print(f"Training curves saved to: {fig_path}")
    print("\nStep 5 done. Next: evaluate this model, then train MobileNet.")