"""Experiment 1: frozen features of three pretrained networks + logistic regression, on the same few-shot samples.
resnet18 = our ImageNet backbone as control, dinov2 = ViT-L/14 (142 M web images), panderm = ViT-L/16 (2 M skin images)"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from torch import nn
from torch.utils.data import DataLoader

from ham10000_fewshot.data import HAM10000, build_transforms
from ham10000_fewshot.metrics import compute_metrics
from ham10000_fewshot.models import build_model
from ham10000_fewshot.splits import get_frames, load_splits
from ham10000_fewshot.train import DEVICE


def resnet18():
    model = build_model("frozen")
    model.fc = nn.Identity()
    return model


def dinov2():
    return timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, img_size=224, num_classes=0)


def panderm():
    """The authors' checkpoint (github.com/SiyuanYan1/PanDerm) in timm's BEiT, which has exactly the same layers."""
    model = timm.models.beit.Beit(embed_dim=1024, depth=24, num_heads=16, init_values=0.1, num_classes=0, global_pool="token")
    state = torch.load("weights/panderm_ll_data6_checkpoint-499.pth", map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")})
    return model


warnings.filterwarnings("ignore", "'C' was deprecated")  # scikit-learn 1.10 renames C to alpha = 1/C
out = Path("results/methods")
out.mkdir(parents=True, exist_ok=True)
df = load_splits("data")
df["row"] = range(len(df))  # position of the image in the feature table
loader = DataLoader(HAM10000(df, build_transforms(False)), batch_size=64)
rows = []
for name, build in {"resnet18": resnet18, "dinov2": dinov2, "panderm": panderm}.items():
    file = out / f"features_{name}.npy"
    if not file.exists():
        model = build().to(DEVICE).eval()
        with torch.no_grad():
            np.save(file, torch.cat([model(x.to(DEVICE)).cpu() for x, _ in loader]).numpy())
    X = normalize(np.load(file))
    for seed in range(10):
        for k in (5, 10, 20):
            train, val, test = get_frames(df, k, seed)
            fits = [LogisticRegression(C=c, max_iter=5000).fit(X[train["row"]], train["label"]) for c in 10.0 ** np.arange(-2, 5)]
            f1 = [compute_metrics(val["label"], fit.predict(X[val["row"]]))["macro_f1"] for fit in fits]
            best = int(np.argmax(f1))  # C chosen on validation
            m = compute_metrics(test["label"], fits[best].predict(X[test["row"]]))
            m["confusion_matrix"] = m["confusion_matrix"].tolist()
            rows.append({"method": name, "regime": "logreg", "k": k, "seed": seed, "C": fits[best].C, "val_macro_f1": f1[best], **m})
    print(name, "done", flush=True)
pd.DataFrame(rows).to_csv(out / "features_runs.csv", index=False)
