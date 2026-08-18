"""
preprocessing.py - image pre-processing for the diabetic retinopathy classifier.

This module turns a retinal image into a model-ready array, and implements the
four variants compared in the pre-processing experiment:

    rgb          - plain resized colour image (the baseline)
    green        - the green channel only (best vessel/lesion contrast)
    green_clahe  - green channel with CLAHE local-contrast enhancement
    bg_subtract  - colour image with Gaussian background subtraction (illumination fix)

Every variant returns the SAME shape - (IMG_SIZE, IMG_SIZE, 3) float32 in [0, 1] -
so the identical model can be trained on each, which is what makes the comparison fair.
"""
import cv2
import numpy as np
from config import IMG_SIZE


# ---------- individual techniques ----------
def extract_green(rgb):
    """Return the green channel (a single-channel image)."""
    return rgb[:, :, 1]


def apply_clahe(gray, clip=2.0, grid=(8, 8)):
    """Contrast-Limited Adaptive Histogram Equalisation on a single-channel image."""
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    return clahe.apply(gray)


def bg_subtract(rgb, sigma=10):
    """Flatten uneven lighting by subtracting a Gaussian-blurred copy of the image."""
    blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma)
    out = cv2.addWeighted(rgb, 4, blur, -4, 128)
    return np.clip(out, 0, 255).astype(np.uint8)


def _to_3ch(gray):
    """Stack a single-channel image into 3 identical channels (so it fits a 3-channel model)."""
    return np.stack([gray, gray, gray], axis=-1)


# ---------- loading ----------
def load_rgb(path):
    """Read an image file and return it as an RGB uint8 array, or None if unreadable."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------- the main entry point ----------
def preprocess(rgb, variant="rgb"):
    """
    Turn an RGB uint8 image into a model-ready (IMG_SIZE, IMG_SIZE, 3) float32
    array in [0, 1], applying the chosen pre-processing variant.
    """
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))   # same size for every variant

    if variant == "rgb":
        out = rgb
    elif variant == "green":
        out = _to_3ch(extract_green(rgb))
    elif variant == "green_clahe":
        out = _to_3ch(apply_clahe(extract_green(rgb)))
    elif variant == "bg_subtract":
        out = bg_subtract(rgb)
    else:
        raise ValueError(f"Unknown variant: {variant!r}. "
                         f"Choose from rgb, green, green_clahe, bg_subtract.")

    return out.astype("float32") / 255.0


def preprocess_file(path, variant="rgb"):
    """Load an image path and preprocess it in one call. Returns None if unreadable."""
    rgb = load_rgb(path)
    return None if rgb is None else preprocess(rgb, variant)


# ---------- self-test: run `python preprocessing.py` to check it works ----------
if __name__ == "__main__":
    import pandas as pd
    import matplotlib.pyplot as plt
    from config import LABELS_CSV, IMAGES_DIR, OUTPUTS_DIR, PREPROCESS_VARIANTS

    df = pd.read_csv(LABELS_CSV)

    # prefer a diseased image so lesions are visible
    diseased = df[df["grade"].isin([2, 3, 4])]
    pick = (diseased if len(diseased) else df).sample(1, random_state=7).iloc[0]

    # locate the image file
    img_path = None
    for ext in (".jpg", ".jpeg", ".png"):
        p = IMAGES_DIR / f"{pick['image']}{ext}"
        if p.exists():
            img_path = p
            break

    if img_path is None:
        print("Could not find an image file to test on - check data/images/.")
        raise SystemExit

    rgb = load_rgb(img_path)
    print(f"Testing on image '{pick['image']}' (grade {pick['grade']})\n")

    fig, axes = plt.subplots(1, len(PREPROCESS_VARIANTS), figsize=(15, 4))
    for ax, v in zip(axes, PREPROCESS_VARIANTS):
        out = preprocess(rgb, v)
        print(f"  {v:12s} -> shape {out.shape}, range [{out.min():.2f}, {out.max():.2f}]")
        ax.imshow(out)
        ax.set_title(v)
        ax.axis("off")

    fig.suptitle(f"Pre-processing variants  (image {pick['image']}, grade {pick['grade']})")
    plt.tight_layout()
    out_png = OUTPUTS_DIR / "preprocessing_check.png"
    plt.savefig(out_png, dpi=120, bbox_inches="tight")
    print(f"\nSaved comparison figure to: {out_png}")
    print("If the four panels look right, Step 3 is done.")