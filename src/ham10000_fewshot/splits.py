"""Metadata, lesion-level splits and k-per-class sampling (no torch needed).

Design decisions (all from the report, section "Dataset"):
  * Splits are made by ``lesion_id``, stratified by ``dx``: 60/20/20, fixed once
    (SPLIT_SEED). Two images of one lesion never end up in different splits.
  * A budget k means k distinct lesions per class, one image each.
  * Budgets are nested for a given seed: the k=5 sample is a subset of k=10,
    which is a subset of k=20. This removes sampling noise between budgets.
  * Validation: up to 20 lesions per class, one image each, FIXED (does not
    depend on the training seed). Test: all images of the test partition,
    natural class distribution.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
SPLIT_SEED = 42
FRACTIONS = (0.6, 0.2, 0.2)  # train pool / val / test
VAL_MAX_LESIONS_PER_CLASS = 20
EXPECTED_IMAGES, EXPECTED_LESIONS = 10015, 7470


def load_metadata(root: str | Path) -> pd.DataFrame:
    """Read HAM10000_metadata.csv and attach the image path of each row.

    ``root`` is the folder with the metadata csv and the jpgs (any sub-folder
    layout, e.g. HAM10000_images_part_1/ and _part_2/).
    """
    root = Path(root)
    # Dataverse delivers the file as "HAM10000_metadata" (no extension); .csv also accepted.
    names = ("HAM10000_metadata", "HAM10000_metadata.csv", "metadata.csv")
    csv = next((root / n for n in names if (root / n).is_file()), None)
    if csv is None:
        raise FileNotFoundError(f"No HAM10000_metadata file in {root}")
    df = pd.read_csv(csv)
    files = {p.stem: p for p in root.rglob("*.jpg")}
    df["path"] = df["image_id"].map(lambda i: str(files[i]) if i in files else None)
    df["label"] = df["dx"].map(CLASS_TO_IDX)
    return df


def check_data(df: pd.DataFrame, strict: bool = True) -> list[str]:
    """Sanity checks. Returns a list of problems (raises if strict and any hard error)."""
    errors, warnings = [], []
    for col in ("image_id", "lesion_id", "dx"):
        if col not in df.columns:
            errors.append(f"missing column {col}")
    if not errors:
        if df["image_id"].duplicated().any():
            errors.append("duplicate image_id")
        if df["path"].isna().any():
            errors.append(f"{int(df['path'].isna().sum())} images listed in metadata but not found on disk")
        unknown = set(df["dx"]) - set(CLASSES)
        if unknown:
            errors.append(f"unknown diagnoses: {unknown}")
        if (df.groupby("lesion_id")["dx"].nunique() > 1).any():
            errors.append("some lesion_id has more than one diagnosis")
        if len(df) != EXPECTED_IMAGES:
            warnings.append(f"{len(df)} images (expected {EXPECTED_IMAGES})")
        if df["lesion_id"].nunique() != EXPECTED_LESIONS:
            warnings.append(f"{df['lesion_id'].nunique()} lesions (expected {EXPECTED_LESIONS})")
    if errors and strict:
        raise ValueError("; ".join(errors))
    return errors + warnings


def make_splits(df: pd.DataFrame, seed: int = SPLIT_SEED, fractions=FRACTIONS) -> pd.DataFrame:
    """Add a ``split`` column in {train, val, test}: by lesion, stratified by dx."""
    assert abs(sum(fractions) - 1) < 1e-9
    rng = np.random.RandomState(seed)
    lesions = df.groupby("lesion_id", sort=True)["dx"].first()
    assignment = {}
    for dx in CLASSES:
        ids = np.array(sorted(lesions.index[lesions == dx]))
        rng.shuffle(ids)
        n_tr = int(round(fractions[0] * len(ids)))
        n_va = int(round(fractions[1] * len(ids)))
        for i in ids[:n_tr]:
            assignment[i] = "train"
        for i in ids[n_tr:n_tr + n_va]:
            assignment[i] = "val"
        for i in ids[n_tr + n_va:]:
            assignment[i] = "test"
    out = df.copy()
    out["split"] = out["lesion_id"].map(assignment)
    return out


def load_splits(root: str | Path, cache: bool = True) -> pd.DataFrame:
    """Metadata + checks + fixed split. The split is written once to root/splits.csv
    and reused afterwards, so everybody works with exactly the same partition."""
    root = Path(root)
    df = load_metadata(root)
    check_data(df)
    cache_file = root / "splits.csv"
    if cache and cache_file.exists():
        saved = pd.read_csv(cache_file)[["image_id", "split"]]
        df = df.merge(saved, on="image_id", how="left")
        if df["split"].isna().any():
            raise ValueError("splits.csv does not cover all images; delete it to regenerate")
        return df
    df = make_splits(df)
    if cache:
        df[["image_id", "lesion_id", "dx", "split"]].to_csv(cache_file, index=False)
    return df


def _one_image_per_lesion(sub: pd.DataFrame, lesion_order: list, rng: np.random.RandomState) -> pd.DataFrame:
    rows = []
    for les in lesion_order:
        imgs = sub[sub["lesion_id"] == les]
        rows.append(imgs.iloc[rng.randint(len(imgs))])
    return pd.DataFrame(rows)


def sample_train(df: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """k distinct lesions per class from the training pool, one image each.

    Nested in k for a fixed seed: for each class the lesions are put in a seeded
    random order and the first k are taken (with a fixed image per lesion).
    """
    pool = df[df["split"] == "train"]
    rng = np.random.RandomState(seed)
    parts = []
    for dx in CLASSES:
        sub = pool[pool["dx"] == dx]
        lesions = np.array(sorted(sub["lesion_id"].unique()))
        if len(lesions) < k:
            raise ValueError(f"class {dx}: only {len(lesions)} lesions in the training pool, k={k}")
        rng.shuffle(lesions)
        picked = _one_image_per_lesion(sub, list(lesions[:k]), np.random.RandomState(rng.randint(2**31)))
        parts.append(picked)
    return pd.concat(parts).reset_index(drop=True)


def sample_val(df: pd.DataFrame, max_per_class: int = VAL_MAX_LESIONS_PER_CLASS, seed: int = SPLIT_SEED) -> pd.DataFrame:
    """Fixed validation set: up to ``max_per_class`` lesions per class, one image each."""
    pool = df[df["split"] == "val"]
    rng = np.random.RandomState(seed)
    parts = []
    for dx in CLASSES:
        sub = pool[pool["dx"] == dx]
        lesions = np.array(sorted(sub["lesion_id"].unique()))
        rng.shuffle(lesions)
        parts.append(_one_image_per_lesion(sub, list(lesions[:max_per_class]), np.random.RandomState(rng.randint(2**31))))
    return pd.concat(parts).reset_index(drop=True)


def get_test(df: pd.DataFrame) -> pd.DataFrame:
    """Test partition: all images, natural class distribution."""
    return df[df["split"] == "test"].reset_index(drop=True)


def get_frames(df: pd.DataFrame, k: int, seed: int):
    """(train, val, test) DataFrames for budget k and seed."""
    return sample_train(df, k, seed), sample_val(df), get_test(df)
