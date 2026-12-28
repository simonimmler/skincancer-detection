"""PanDerm (frozen skin foundation model) and the logistic regression on top, as in src/features.py."""
import warnings

import numpy as np
import timm
import torch
from sklearn.linear_model import LogisticRegression

from .metrics import compute_metrics

warnings.filterwarnings("ignore", "'C' was deprecated")  # scikit-learn 1.10 renames C to alpha = 1/C


def panderm():
    model = timm.models.beit.Beit(embed_dim=1024, depth=24, num_heads=16, init_values=0.1, num_classes=0, global_pool="token")
    state = torch.load("weights/panderm_ll_data6_checkpoint-499.pth", map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")})
    return model


def fit_logreg(X_train, y_train, X_val, y_val):
    """Features with length 1 go in, C is chosen on validation macro-F1."""
    fits = [LogisticRegression(C=c, max_iter=5000).fit(X_train, y_train) for c in 10.0 ** np.arange(-2, 5)]
    return max(fits, key=lambda fit: compute_metrics(y_val, fit.predict(X_val))["macro_f1"])
