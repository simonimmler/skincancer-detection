"""Experiments 2 and 3: few-shot runs with the unchanged recipe of scenario 1, ten seeds, all on this computer.
baseline = ImageNet weights, byol = weights from byol.py, crop = ImageNet weights on the images from crop.py
Several cards can run this script at the same time, they share the runs."""
from contextlib import redirect_stdout
import fcntl
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from ham10000_fewshot.data import get_loaders
from ham10000_fewshot.metrics import compute_metrics
from ham10000_fewshot.train import DEVICE, train

METHODS = {"baseline": {}, "byol": {"weights": "results/methods/byol.pt"}, "crop": {"root": "data_crop"}}
NEEDS = {"baseline": "data/splits.csv", "byol": "results/methods/byol.pt", "crop": "data_crop/splits.csv"}  # finished before
RUNS = [(method, regime, k, seed) for seed in range(10) for method in METHODS for k in (5, 10, 20) for regime in ("frozen", "finetune")]
out = Path("results/methods")
(out / "probs").mkdir(parents=True, exist_ok=True)


def finished():
    """Runs that are in the table, from all cards."""
    if not (out / "runs.csv").exists():
        return set()
    return set(pd.read_csv(out / "runs.csv")[["method", "regime", "k", "seed"]].itertuples(index=False, name=None))


def open_runs():
    """One open run after the other. While a card works on a run its file is locked, so the others skip it.
    The lock also ends when the program crashes. Returns when all runs are done, also those of the other cards."""
    again = True
    while again:
        again = False
        for run in RUNS:
            if not Path(NEEDS[run[0]]).exists():
                continue
            with open(out / "probs" / "{}_{}_k{}_seed{}.npy".format(*run), "ab") as file:
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    again = True
                    continue
                if run not in finished():
                    again = True
                    yield *run, file.name
        time.sleep(5)


for method, regime, k, seed, file in open_runs():
    start = time.time()
    with redirect_stdout(None):  # no line per epoch
        model, best_epoch, val_f1 = train(regime, k, seed, **METHODS[method])
    test = get_loaders(METHODS[method].get("root", "data"), k, seed)[2]
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(x.to(DEVICE)).softmax(1).cpu() for x, _ in test]).numpy()
    np.save(file, p)  # for logit correction and ensembles
    m = compute_metrics(test.dataset.labels, p.argmax(1))
    m["confusion_matrix"] = m["confusion_matrix"].tolist()
    row = {"method": method, "regime": regime, "k": k, "seed": seed, "best_epoch": best_epoch,
           "val_macro_f1": val_f1, "seconds": round(time.time() - start), **m}
    with open(out / "runs.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one card at a time
        table = (out / "runs.csv").read_text() if (out / "runs.csv").exists() else ""
        (out / "runs.tmp").write_text(table + pd.DataFrame([row]).to_csv(index=False, header=not table))
        (out / "runs.tmp").replace(out / "runs.csv")  # after every run, never half-written
    print(f"{time.strftime('%H:%M')} {len(finished())} of {len(RUNS)} runs done", flush=True)
