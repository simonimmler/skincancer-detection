"""Training with early stopping on validation macro-F1 (report, Table 1 and methodology)."""
import copy

import torch
from torch import nn

from .data import get_loaders
from .metrics import compute_metrics
from .models import build_model

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def evaluate(model, loader) -> dict:
    """compute_metrics of the model on one loader (macro_f1, balanced_acc, recall_<class>, ...)."""
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        y_true.append(y)
        y_pred.append(model(x.to(DEVICE)).argmax(1).cpu())
    return compute_metrics(torch.cat(y_true), torch.cat(y_pred))


def train(regime: str, k: int, seed: int, root="data", max_epochs=100, patience=15, extra_transform=None,
          weights=None):
    """One run with the recipe of the report. Stops once validation macro-F1 has not improved for
    `patience` epochs and returns (model with the best weights, best epoch, best val macro-F1).
    `weights`: file with other start weights than ImageNet, without the head (see src/byol.py)."""
    torch.manual_seed(seed)
    train_loader, val_loader, _ = get_loaders(root, k, seed, extra_transform=extra_transform)
    model = build_model(regime)
    if weights:
        missing = model.load_state_dict(torch.load(weights, map_location="cpu"), strict=False).missing_keys
        assert missing == ["fc.weight", "fc.bias"], missing  # everything but the new head comes from the file
    model = model.to(DEVICE)
    backbone = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]  # [] if frozen
    opt = torch.optim.AdamW([{"params": backbone, "lr": 1e-4 if regime == "finetune" else 1e-3},
                             {"params": model.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max_epochs)
    best_f1, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, max_epochs + 1):
        model.train(regime != "frozen")  # frozen: eval mode, so BatchNorm keeps its ImageNet statistics
        for x, y in train_loader:
            loss = nn.functional.cross_entropy(model(x.to(DEVICE)), y.to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        f1 = evaluate(model, val_loader)["macro_f1"]
        print(f"{regime} k={k} seed={seed} epoch {epoch}: val macro-F1 {f1:.3f}")
        if f1 > best_f1:
            best_f1, best_epoch, best_state = f1, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, best_epoch, best_f1
