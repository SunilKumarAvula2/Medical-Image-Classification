"""
experiment.py - the pre-processing comparison (the highlighted research question).

It trains the SAME MobileNet transfer-learning setup on each of the four pre-processing
variants (rgb, green, green_clahe, bg_subtract) and compares them on the test set.
Because only the pre-processing changes - the model, the split and the training are
identical - any difference in the results is caused by the pre-processing itself.

Run:  python experiment.py
(Slow-ish on CPU: it extracts MobileNet features for each variant. Features are cached,
 so re-runs are fast.)
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import accuracy_score, cohen_kappa_score
import matplotlib.pyplot as plt

from config import (IMAGES_DIR, OUTPUTS_DIR, IMG_SIZE, NUM_CLASSES,
                    SEED, BATCH_SIZE, PREPROCESS_VARIANTS)
from preprocessing import preprocess_file

tf.random.set_seed(SEED)
np.random.seed(SEED)


def path_for(name):
    for ext in (".jpg", ".jpeg", ".png"):
        p = IMAGES_DIR / f"{name}{ext}"
        if p.exists():
            return p
    return None


def build_arrays(rows, variant):
    X = np.zeros((len(rows), IMG_SIZE, IMG_SIZE, 3), dtype="uint8")
    y = np.zeros(len(rows), dtype="int64")
    k = 0
    for _, r in rows.iterrows():
        p = path_for(r["image"])
        if p is None:
            continue
        arr = preprocess_file(p, variant)
        if arr is None:
            continue
        X[k] = (arr * 255).astype("uint8")
        y[k] = int(r["grade"])
        k += 1
    return X[:k], y[:k]


def extract_features(base, X, chunk=256):
    feats = []
    for i in range(0, len(X), chunk):
        batch = preprocess_input(X[i:i + chunk].astype("float32"))
        feats.append(base.predict(batch, batch_size=BATCH_SIZE, verbose=0))
    return np.concatenate(feats)


def run_variant(base, splits, variant):
    """Train + evaluate the head for one pre-processing variant. Features are cached."""
    fcache = OUTPUTS_DIR / f"expfeat_{variant}.npz"
    if fcache.exists():
        d = np.load(fcache)
        Ftr, ytr, Fva, yva, Fte, yte = (d["Ftr"], d["ytr"], d["Fva"],
                                        d["yva"], d["Fte"], d["yte"])
    else:
        print(f"  [{variant}] preprocessing + extracting features (one-time)...")
        Xtr, ytr = build_arrays(splits[splits.split == "train"], variant)
        Xva, yva = build_arrays(splits[splits.split == "val"], variant)
        Xte, yte = build_arrays(splits[splits.split == "test"], variant)
        Ftr, Fva, Fte = (extract_features(base, Xtr),
                         extract_features(base, Xva),
                         extract_features(base, Xte))
        np.savez_compressed(fcache, Ftr=Ftr, ytr=ytr, Fva=Fva, yva=yva, Fte=Fte, yte=yte)

    head = models.Sequential([
        layers.Input((Ftr.shape[1],)),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    head.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    head.fit(Ftr, ytr, validation_data=(Fva, yva), epochs=30, batch_size=BATCH_SIZE,
             callbacks=[callbacks.EarlyStopping(monitor="val_accuracy",
                                                patience=5, restore_best_weights=True)],
             verbose=0)

    pred = head.predict(Fte, verbose=0).argmax(axis=1)
    acc = accuracy_score(yte, pred)
    kappa = cohen_kappa_score(yte, pred, weights="quadratic")
    return acc, kappa


if __name__ == "__main__":
    splits = pd.read_csv(OUTPUTS_DIR / "splits.csv")
    base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3),
                       include_top=False, weights="imagenet", pooling="avg")
    base.trainable = False

    results = []
    for v in PREPROCESS_VARIANTS:
        print(f"\n=== variant: {v} ===")
        acc, kappa = run_variant(base, splits, v)
        print(f"  test accuracy: {acc:.3f}   quadratic kappa: {kappa:.3f}")
        results.append({"variant": v, "accuracy": round(acc, 3), "quadratic_kappa": round(kappa, 3)})

    df = pd.DataFrame(results).sort_values("quadratic_kappa", ascending=False)
    print("\n==================  PRE-PROCESSING COMPARISON  ==================")
    print(df.to_string(index=False))
    df.to_csv(OUTPUTS_DIR / "preprocessing_experiment.csv", index=False)

    # bar chart of kappa by variant
    order = [r["variant"] for r in results]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar([r["variant"] for r in results], [r["quadratic_kappa"] for r in results],
           color=["#0F6E84", "#1C7C8C", "#2EC4B6", "#E0A458"])
    ax.set_ylabel("Quadratic weighted kappa (test)")
    ax.set_title("Effect of pre-processing on MobileNet performance")
    for i, r in enumerate(results):
        ax.text(i, r["quadratic_kappa"], f"{r['quadratic_kappa']:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    fig_path = OUTPUTS_DIR / "preprocessing_experiment.png"
    plt.savefig(fig_path, dpi=120, bbox_inches="tight")
    print(f"\nSaved comparison table + chart to outputs/ .")
    print("This table and chart are the core result of your research question.")