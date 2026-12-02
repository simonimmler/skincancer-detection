"""Short data analysis for the report: class counts, images per lesion, split sizes.

    python -m ham10000_fewshot.analysis --root data/ham10000 --out report_data

Writes CSV tables and two PNG figures to --out and prints the tables.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .splits import CLASSES, VAL_MAX_LESIONS_PER_CLASS, load_splits, sample_val


def analyse(df: pd.DataFrame, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    imgs_per_lesion = df.groupby("lesion_id").size()

    counts = pd.DataFrame({
        "images": df["dx"].value_counts(),
        "lesions": df.groupby("dx")["lesion_id"].nunique(),
    }).loc[CLASSES]
    counts["images_%"] = (100 * counts["images"] / counts["images"].sum()).round(1)
    counts["images_per_lesion"] = (counts["images"] / counts["lesions"]).round(2)
    counts.loc["total"] = [counts["images"].sum(), counts["lesions"].sum(), 100.0,
                           round(len(df) / df["lesion_id"].nunique(), 2)]

    hist = imgs_per_lesion.clip(upper=5).value_counts().sort_index()
    hist.index = [str(i) if i < 5 else "5+" for i in hist.index]
    hist = hist.rename("lesions").to_frame()
    hist["lesions_%"] = (100 * hist["lesions"] / hist["lesions"].sum()).round(1)

    split_lesions = df.groupby(["dx", "split"])["lesion_id"].nunique().unstack().loc[CLASSES]
    split_images = df.groupby(["dx", "split"]).size().unstack().loc[CLASSES]
    val = sample_val(df)
    split_table = pd.concat({"lesions": split_lesions, "images": split_images}, axis=1)
    split_table[("used", "val_set")] = val.groupby("dx").size()
    min_pool = split_lesions["train"].min()

    counts.to_csv(out / "class_counts.csv")
    hist.to_csv(out / "images_per_lesion.csv")
    split_table.to_csv(out / "split_sizes.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    counts.loc[CLASSES, "images"].plot.bar(ax=ax[0], color="#4c72b0", log=True)
    ax[0].set(title="Images per class (log scale)", xlabel="", ylabel="images")
    hist["lesions"].plot.bar(ax=ax[1], color="#55a868")
    ax[1].set(title="Images per lesion", xlabel="images of the same lesion", ylabel="lesions")
    for a in ax:
        a.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(out / "data_overview.png", dpi=200)

    print("== Class counts ==\n", counts.to_string(), sep="")
    print("\n== Images per lesion ==\n", hist.to_string(), sep="")
    print("\n== Split sizes (by lesion) ==\n", split_table.to_string(), sep="")
    print(f"\nSmallest training pool: {min_pool} lesions (largest budget k=20 needs 20; "
          f"validation capped at {VAL_MAX_LESIONS_PER_CLASS} lesions/class).")
    print(f"Lesions with more than one image: {(imgs_per_lesion > 1).mean() * 100:.1f} %")
    return {"counts": counts, "hist": hist, "splits": split_table}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with HAM10000_metadata.csv and the images")
    ap.add_argument("--out", default="report_data")
    a = ap.parse_args()
    analyse(load_splits(a.root), Path(a.out))
