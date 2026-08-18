"""
config.py - central configuration for the diabetic retinopathy project.
Every other script imports its paths and settings from here.
Run this file on its own (python config.py) to check it can find your data.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# --- Data locations ---
DATA_DIR   = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"

def _find_labels():
    for name in ("balanced_labels.csv", "all_labels.csv"):
        p = DATA_DIR / name
        if p.exists():
            return p
    return DATA_DIR / "balanced_labels.csv"

LABELS_CSV = _find_labels()

# --- Output locations (created automatically if missing) ---
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR  = BASE_DIR / "models"
WEB_DIR     = BASE_DIR / "web"
for _d in (OUTPUTS_DIR, MODELS_DIR, WEB_DIR):
    _d.mkdir(exist_ok=True)

# --- Classes: ICDR diabetic retinopathy grades ---
GRADE_NAMES = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative"}
NUM_CLASSES = 5

# --- Image and training settings ---
IMG_SIZE   = 224
BATCH_SIZE = 32
SEED       = 42
VAL_SPLIT  = 0.15
TEST_SPLIT = 0.15

PREPROCESS_VARIANTS = ["rgb", "green", "green_clahe", "bg_subtract"]

if __name__ == "__main__":
    print("Project root :", BASE_DIR)
    print("Labels CSV   :", LABELS_CSV, "(exists:", LABELS_CSV.exists(), ")")
    print("Images dir   :", IMAGES_DIR, "(exists:", IMAGES_DIR.exists(), ")")
    _exts = (".jpg", ".jpeg", ".png")
    n_images = len([p for p in IMAGES_DIR.glob("*") if p.suffix.lower() in _exts]) if IMAGES_DIR.exists() else 0
    print("Images found :", n_images)
    if n_images and LABELS_CSV.exists():
        print("\nAll set - the project can see your data. Ready for Step 3.")
    else:
        print("\nData not found yet - put balanced_labels.csv and the images into the data/ folder.")