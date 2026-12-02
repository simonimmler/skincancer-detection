from pathlib import Path
import time

import pandas as pd
from matplotlib.figure import Figure

from ham10000_fewshot.data import get_loaders
from ham10000_fewshot.train import evaluate, train

REGIMES = ("frozen", "finetune", "scratch")
out = Path("results/grid")
out.mkdir(parents=True, exist_ok=True)
test_loader = get_loaders("data", k=5, seed=0)[2]  # the test set is the same for every k and seed

rows = []
for seed in (0, 1, 2):
    for k in (5, 10, 20):
        for regime in REGIMES:
            start = time.time()
            model, best_epoch, val_f1 = train(regime, k, seed)
            seconds = round(time.time() - start)
            m = evaluate(model, test_loader)  # test set once per run, with the best validation weights
            m["confusion_matrix"] = m["confusion_matrix"].tolist()
            rows.append({"regime": regime, "k": k, "seed": seed, "best_epoch": best_epoch,
                         "val_macro_f1": val_f1, "seconds": seconds, **m})
            pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)  # after every run, so nothing is lost

table = pd.DataFrame(rows).groupby(["regime", "k"])[["macro_f1", "balanced_acc", "best_epoch", "seconds"]]
table = table.agg(["mean", "std"]).round(3)  # std = sample standard deviation over the seeds
table.to_csv(out / "table.csv")
print(table)

fig = Figure(figsize=(5, 3.5), layout="tight")
ax = fig.subplots()
for regime, color, marker in zip(REGIMES, ("#2a78d6", "#eb6834", "#1baf7a"), "os^"):
    f1 = table.loc[regime, "macro_f1"]
    ax.errorbar(f1.index, f1["mean"], yerr=f1["std"], label=regime, color=color, marker=marker, capsize=3)
ax.set(xlabel="labelled lesions per class (k)", ylabel="test macro-F1 (mean ± SD over seeds)", xticks=(5, 10, 20))
ax.legend()
fig.savefig(out / "macro_f1.png", dpi=200)
