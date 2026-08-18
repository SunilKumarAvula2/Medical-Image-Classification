"""
evaluate.py - properly evaluate the trained models on the held-out TEST set.

The test set was never used during training, so these numbers are the honest measure
of performance. For each model it reports:
  * overall accuracy
  * precision, recall and F1 for every grade (so rare-grade performance is visible)
  * a confusion matrix (saved as a figure)
  * quadratic weighted kappa (the right metric for an ordered 0-4 grading scale)

Run:  python evaluate.py
"""
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix,
                             cohen_kappa_score, accuracy_score)

from config import IMAGES_DIR, OUTPUTS_DIR, MODELS_DIR, IMG_SIZE, GRADE_NAMES, NUM_CLASSES
from preprocessing import preprocess_file

VARIANT = "rgb"   # both models were trained on the plain colour images


def path_for(name):
    for ext in (".jpg", ".jpeg", ".png"):
        p = IMAGES_DIR / f"{name}{ext}"
        if p.exists():
            return p
    return None


def build_test():
    splits = pd.read_csv(OUTPUTS_DIR / "splits.csv")
    d = splits[splits.split == "test"]
    X = np.zeros((len(d), IMG_SIZE, IMG_SIZE, 3), dtype="uint8")
    y = np.zeros(len(d), dtype="int64")
    k = 0
    for _, r in d.iterrows():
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


def evaluate(name, model_path, X, y):
    model = tf.keras.models.load_model(model_path)
    pred = model.predict(X, batch_size=32, verbose=0).argmax(axis=1)

    acc = accuracy_score(y, pred)
    kappa = cohen_kappa_score(y, pred, weights="quadratic")
    names = [GRADE_NAMES[i] for i in range(NUM_CLASSES)]

    print(f"\n===================  {name}  ===================")
    print(f"Accuracy: {acc:.3f}    Quadratic weighted kappa: {kappa:.3f}\n")
    print(classification_report(y, pred, labels=list(range(NUM_CLASSES)),
                                target_names=names, digits=3, zero_division=0))

    # confusion matrix figure
    cm = confusion_matrix(y, pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES)); ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    ax.set_xlabel("Predicted grade"); ax.set_ylabel("True grade")
    ax.set_title(f"{name} - confusion matrix")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    plt.tight_layout()
    out_png = OUTPUTS_DIR / f"confusion_{name}.png"
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved to: {out_png}")

    return {"model": name, "accuracy": round(acc, 3), "quadratic_kappa": round(kappa, 3)}


if __name__ == "__main__":
    X, y = build_test()
    print(f"Evaluating on {len(X):,} test images (never seen during training).")

    results = []
    for name, mp in [("baseline_cnn", MODELS_DIR / "baseline_cnn.keras"),
                     ("mobilenet",    MODELS_DIR / "mobilenet.keras")]:
        if mp.exists():
            results.append(evaluate(name, mp, X, y))
        else:
            print(f"\nSkipping {name} - {mp.name} not found (train it first).")

    if results:
        summary = pd.DataFrame(results)
        print("\n==================  SUMMARY  ==================")
        print(summary.to_string(index=False))
        summary.to_csv(OUTPUTS_DIR / "evaluation_summary.csv", index=False)
        print(f"\nSaved summary table to: {OUTPUTS_DIR / 'evaluation_summary.csv'}")
        print("These numbers and the confusion matrices go into your Results chapter.")