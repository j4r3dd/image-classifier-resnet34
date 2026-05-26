"""
src/model.py
ResNet-34 transfer learning setup for CIFAR-10 classification.

Strategy:
  1. Load ResNet-34 pretrained on ImageNet.
  2. Freeze all layers (keep pretrained features intact).
  3. Unfreeze layer3, layer4, and fc for domain-specific fine-tuning.
  4. Replace fc head with Linear(512 → 10) for CIFAR-10.
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


def build_model(
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = config.PRETRAINED,
    freeze_backbone: bool = config.FREEZE_BACKBONE,
    unfreeze_layers: list = None,
) -> nn.Module:
    """
    Build a fine-tuned ResNet-34 model.

    Args:
        num_classes:      Number of output classes.
        pretrained:       Load ImageNet pretrained weights.
        freeze_backbone:  If True, freeze all layers first.
        unfreeze_layers:  List of layer names to unfreeze for fine-tuning.

    Returns:
        nn.Module: The configured ResNet-34 model.
    """
    if unfreeze_layers is None:
        unfreeze_layers = config.UNFREEZE_LAYERS

    # Load pretrained ResNet-34
    weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet34(weights=weights)

    # Step 1: Freeze all parameters
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Step 2: Unfreeze specified layers
    for layer_name in unfreeze_layers:
        layer = getattr(model, layer_name, None)
        if layer is not None:
            for param in layer.parameters():
                param.requires_grad = True

    # Step 3: Replace the classification head
    in_features = model.fc.in_features  # 512 for ResNet-34
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )

    return model


def count_parameters(model: nn.Module) -> dict:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "trainable_pct": round(trainable / total * 100, 2),
    }


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: str = config.DEVICE,
) -> tuple:
    """
    Load a saved model checkpoint.

    Args:
        model:           The model architecture (must match checkpoint).
        checkpoint_path: Path to the .pth checkpoint file.
        device:          Device to map the weights to.

    Returns:
        Tuple of (model, checkpoint_dict)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[Checkpoint] Loaded from '{checkpoint_path}'")
    print(f"  Epoch: {checkpoint.get('epoch', '?')} | "
          f"Val Acc: {checkpoint.get('val_acc', '?'):.4f}")
    return model, checkpoint


def save_checkpoint(
    model: nn.Module,
    path: str,
    epoch: int,
    val_acc: float,
    optimizer_state: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> None:
    """
    Save a model checkpoint.

    Args:
        model:           Model to save.
        path:            File path for the checkpoint.
        epoch:           Current training epoch.
        val_acc:         Validation accuracy at this epoch.
        optimizer_state: Optional optimizer state dict.
        extra:           Optional extra metadata to include.
    """
    payload = {
        "epoch": epoch,
        "val_acc": val_acc,
        "model_state_dict": model.state_dict(),
    }
    if optimizer_state is not None:
        payload["optimizer_state_dict"] = optimizer_state
    if extra:
        payload.update(extra)

    torch.save(payload, path)
    print(f"[Checkpoint] Saved to '{path}' (epoch={epoch}, val_acc={val_acc:.4f})")
