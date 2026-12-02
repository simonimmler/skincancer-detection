"""ResNet-18 in the three training regimes of the report (Table 1)."""
from torch import nn
from torchvision.models import resnet18


def build_model(regime: str) -> nn.Module:
    """'frozen' and 'finetune' start from ImageNet weights (IMAGENET1K_V1), 'scratch' from random ones.
    The 1000-class head is replaced by a new 7-class linear layer. In 'frozen' only this layer
    trains; keep the model in eval mode there, so BatchNorm keeps its ImageNet statistics."""
    assert regime in ("frozen", "finetune", "scratch"), regime
    model = resnet18(weights=None if regime == "scratch" else "IMAGENET1K_V1")
    model.requires_grad_(regime != "frozen")
    model.fc = nn.Linear(512, 7)  # new head, always trainable (3,591 parameters)
    return model
