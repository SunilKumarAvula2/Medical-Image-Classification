"""
data_split.py - load the labels and make a leak-free train/validation/test split.

The key idea: split by PATIENT, not by image. Each patient has a left and a
right eye; if one eye landed in training and the other in test, the model could
score well by recognising the patient rather than the disease. Splitting on
patient_id keeps both eyes of a person on the same side, so the test score is honest.

Run `python data_split.py` to build the split and save it to outputs/splits.csv.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from config import LABELS_CSV, IMAGES_DIR, OUTPUTS_DIR, SEED, VAL_SPLIT, TEST_SPLIT, GRADE_NAMES


def _image_path(name):
    """Find the file for an image name like '41514_left', or None if missing."""
    for ext in (".jpg", ".jpeg", ".png"):
        p = IMAGES_DIR / f"{name}{ext}"
        if p.exists():
            return p
    return None


def load_labels():
    """Load balanced_labels.csv, add the file path, and keep only rows whose image exists."""
    df = pd.read_csv(LABELS_CSV)
    if "grade" not in df.columns and "level" in df.columns:
        df = df.rename(columns={"level": "grade"})
    if "patient_id" not in df.columns:
        df["patient_id"] = df["image"].str.replace(r"_(left|right)$", "", regex=True)
    df["path"] = df["image"].apply(_image_path)
    missing = df["path"].isna().sum()
    if missing:
        print(f"Note: {missing} labelled images were not found on disk and will be skipped.")
    return df[df["path"].notna()].reset_index(drop=True)


def make_split(df, val_size=VAL_SPLIT, test_size=TEST_SPLIT, seed=SEED):
    """
    Split by patient into train/val/test. Returns the same df with a new
    'split' column ('train', 'val' or 'test'). Splitting is done on unique
    patient_ids so no patient appears in more than one set.
    """
    patients = df.drop_duplicates("patient_id")[["patient_id", "grade"]]

    # first peel off the test patients, then split the rest into train/val
    train_val_p, test_p = train_test_split(
        patients["patient_id"], test_size=test_size, random_state=seed,
        stratify=patients["grade"])
    train_val = patients[patients["patient_id"].isin(train_val_p)]
    rel_val = val_size / (1.0 - test_size)   # val fraction of the remaining data
    train_p, val_p = train_test_split(
        train_val["patient_id"], test_size=rel_val, random_state=seed,
        stratify=train_val["grade"])

    split_of = {}
    for pid in train_p: split_of[pid] = "train"
    for pid in val_p:   split_of[pid] = "val"
    for pid in test_p:  split_of[pid] = "test"
    df = df.copy()
    df["split"] = df["patient_id"].map(split_of)
    return df


def _report(df):
    print(f"\nTotal usable images: {len(df):,}  |  patients: {df['patient_id'].nunique():,}\n")
    for split in ("train", "val", "test"):
        part = df[df["split"] == split]
        counts = part["grade"].value_counts().sort_index()
        dist = ", ".join(f"{GRADE_NAMES[g]}:{counts.get(g, 0)}" for g in range(5))
        print(f"  {split:5s}: {len(part):5,} images, {part['patient_id'].nunique():5,} patients  ({dist})")

    # leak check: no patient should appear in more than one split
    leak = df.groupby("patient_id")["split"].nunique().max()
    print(f"\nLeak check (max splits any patient appears in): {leak}  ->",
          "OK, no leakage." if leak == 1 else "PROBLEM: a patient spans splits!")


if __name__ == "__main__":
    df = load_labels()
    df = make_split(df)
    _report(df)
    out = OUTPUTS_DIR / "splits.csv"
    df[["image", "grade", "patient_id", "split"]].to_csv(out, index=False)
    print(f"\nSaved split to: {out}")
    print("If the leak check says OK, Step 4 is done.")