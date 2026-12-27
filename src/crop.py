"""Experiment 3: cut every image to its lesion -> data_crop/, same file names and the same splits.csv.
Square box around the expert mask, 1.4 times the lesion (Mahbod et al. 2020), moved so that it stays inside the image."""
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image

masks = zipfile.ZipFile("data/HAM10000_segmentations_lesion_tschandl.zip")
names = {Path(n).name[:12]: n for n in masks.namelist() if n.endswith("_segmentation.png") and "MACOSX" not in n}
out = Path("data_crop")
out.mkdir(exist_ok=True)
for path in Path("data").rglob("*.jpg"):
    img = Image.open(path).convert("RGB")
    ys, xs = np.nonzero(np.array(Image.open(masks.open(names[path.stem])).convert("L")))
    side = int(min(1.4 * max(np.ptp(xs) + 1, np.ptp(ys) + 1), *img.size))
    left = int(np.clip((xs.min() + xs.max() - side) / 2, 0, img.width - side))
    top = int(np.clip((ys.min() + ys.max() - side) / 2, 0, img.height - side))
    img.crop((left, top, left + side, top + side)).save(out / path.name, quality=95)
shutil.copy("data/HAM10000_metadata", out)
shutil.copy("data/splits.csv", out / "splits.tmp")
(out / "splits.tmp").replace(out / "splits.csv")  # last, so its presence means that all crops are there
