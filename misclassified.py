"""
misclassified.py - build Figure 5.3: a grid of misclassified test images,
each labelled with its true grade and the model's predicted grade.

It loads your trained MobileNet model, runs it on the test set, finds the images
it got wrong, and shows one example of each of the most common error types - which
is exactly what supports the qualitative discussion (Section 5.5).

Run:  python misclassified.py
Produces: outputs/misclassified_examples.png
"""
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from collections import Counter

from config import IMAGES_DIR, OUTPUTS_DIR, MODELS_DIR, GRADE_NAMES
from preprocessing import preprocess_file, load_rgb

VARIANT = "rgb"   # the deployed model was trained on plain colour images


def path_for(name):
    for ext in (".jpg", ".jpeg", ".png"):
        p = IMAGES_DIR / f"{name}{ext}"
        if p.exists():
            return p
    return None


# 1) load the test split
splits = pd.read_csv(OUTPUTS_DIR / "splits.csv")
test = splits[splits.split == "test"].reset_index(drop=True)

# 2) build the model-ready image array (same as training/evaluation)
X, kept_rows = [], []
for _, r in test.iterrows():
    p = path_for(r["image"])
    if p is None:
        continue
    arr = preprocess_file(p, VARIANT)
    if arr is None:
        continue
    X.append((arr * 255).astype("uint8"))
    kept_rows.append(r)
X = np.array(X)
kept = pd.DataFrame(kept_rows).reset_index(drop=True)

# 3) predict and find the mistakes
model = tf.keras.models.load_model(MODELS_DIR / "mobilenet.keras")
kept["pred"] = model.predict(X, batch_size=32, verbose=0).argmax(axis=1)
mis = kept[kept["grade"] != kept["pred"]].reset_index(drop=True)
print(f"{len(mis)} misclassified of {len(kept)} test images")

# 4) choose a spread: one example of each of the most common (true -> predicted) errors
pairs = Counter(zip(mis["grade"], mis["pred"]))
chosen = []
for (true_g, pred_g), _ in pairs.most_common(9):
    row = mis[(mis["grade"] == true_g) & (mis["pred"] == pred_g)].iloc[0]
    chosen.append(row)

# 5) plot a grid
cols = 3
rows = int(np.ceil(len(chosen) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.3))
axes = np.array(axes).reshape(-1)
for ax in axes:
    ax.axis("off")
for ax, row in zip(axes, chosen):
    img = load_rgb(path_for(row["image"]))
    if img is not None:
        ax.imshow(img)
    ax.set_title(f"True: {GRADE_NAMES[row['grade']]}\nPredicted: {GRADE_NAMES[row['pred']]}", fontsize=10)
    ax.axis("off")
plt.suptitle("Examples of misclassified test images", fontsize=13)
plt.tight_layout()

out = OUTPUTS_DIR / "misclassified_examples.png"
plt.savefig(out, dpi=120, bbox_inches="tight")
print(f"Saved {out}")
print("Insert this as Figure 5.3 in the dissertation.")