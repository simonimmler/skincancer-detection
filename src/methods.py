"""Experiments 2 and 3: few-shot runs with the unchanged recipe of scenario 1, ten seeds, all on this computer.
baseline = ImageNet weights, byol = weights from byol.py, crop = ImageNet weights on the images from crop.py"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from ham10000_fewshot.data import get_loaders
from ham10000_fewshot.metrics import compute_metrics
from ham10000_fewshot.train import DEVICE, train

METHODS = {"baseline": {}}  # byol and crop only if their script has finished
if Path("results/methods/byol.pt").exists():
    METHODS["byol"] = {"weights": "results/methods/byol.pt"}
if Path("data_crop/splits.csv").exists():
    METHODS["crop"] = {"root": "data_crop"}
out = Path("results/methods")
(out / "probs").mkdir(parents=True, exist_ok=True)
tests = {method: get_loaders(options.get("root", "data"), k=5, seed=0)[2] for method, options in METHODS.items()}

rows = pd.read_csv(out / "runs.csv").to_dict("records") if (out / "runs.csv").exists() else []  # resume
done = {(r["method"], r["regime"], r["k"], r["seed"]) for r in rows}
for seed in range(10):
    for method, options in METHODS.items():
        for k in (5, 10, 20):
            for regime in ("frozen", "finetune"):
                if (method, regime, k, seed) in done:
                    continue
                start = time.time()
                model, best_epoch, val_f1 = train(regime, k, seed, **options)
                model.eval()
                with torch.no_grad():
                    p = torch.cat([model(x.to(DEVICE)).softmax(1).cpu() for x, _ in tests[method]]).numpy()
                np.save(out / "probs" / f"{method}_{regime}_k{k}_seed{seed}.npy", p)  # for logit correction and ensembles
                m = compute_metrics(tests[method].dataset.labels, p.argmax(1))
                m["confusion_matrix"] = m["confusion_matrix"].tolist()
                rows.append({"method": method, "regime": regime, "k": k, "seed": seed, "best_epoch": best_epoch,
                             "val_macro_f1": val_f1, "seconds": round(time.time() - start), **m})
                pd.DataFrame(rows).to_csv(out / "runs.tmp", index=False)
                (out / "runs.tmp").replace(out / "runs.csv")  # after every run, never half-written
                print(f"{time.strftime('%H:%M')} {len(rows)} of {60 * len(METHODS)} runs done", flush=True)
