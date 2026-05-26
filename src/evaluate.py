"""
src/evaluate.py
Evaluation utilities: accuracy, per-class metrics, confusion matrix.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from typing import Optional
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: str = config.DEVICE,
    class_names: list = None,
) -> dict:
    """
    Evaluate the model on a DataLoader and compute detailed metrics.

    Args:
        model:       Trained model.
        loader:      DataLoader (test or val).
        device:      Device to run inference on.
        class_names: Optional list of class label strings.

    Returns:
        dict with keys: accuracy, per_class_accuracy, confusion_matrix,
                        all_preds, all_labels.
    """
    if class_names is None:
        class_names = config.CLASS_NAMES

    model.eval()
    model.to(device)

    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Overall accuracy
    accuracy = (all_preds == all_labels).mean()

    # Per-class accuracy
    per_class_acc = {}
    for cls_idx, cls_name in enumerate(class_names):
        mask = all_labels == cls_idx
        if mask.sum() > 0:
            per_class_acc[cls_name] = (all_preds[mask] == all_labels[mask]).mean()
        else:
            per_class_acc[cls_name] = 0.0

    # Confusion matrix
    num_classes = len(class_names)
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true, pred in zip(all_labels, all_preds):
        confusion_matrix[true][pred] += 1

    return {
        "accuracy": float(accuracy),
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": confusion_matrix,
        "all_preds": all_preds,
        "all_labels": all_labels,
    }


def print_evaluation_report(results: dict, class_names: list = None) -> None:
    """Pretty-print an evaluation report to console."""
    if class_names is None:
        class_names = config.CLASS_NAMES

    print("\n" + "=" * 55)
    print(f"  EVALUATION REPORT")
    print(f"  Overall Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print("=" * 55)
    print(f"  {'Class':<14} {'Accuracy':>10}")
    print("-" * 30)
    for cls_name, acc in results["per_class_accuracy"].items():
        print(f"  {cls_name:<14} {acc:>10.4f}")
    print("=" * 55)


def compute_top_k_accuracy(
    model: nn.Module,
    loader: DataLoader,
    k: int = 3,
    device: str = config.DEVICE,
) -> float:
    """
    Compute top-k accuracy.

    Returns the fraction of samples where the true label is in
    the model's top-k predictions.
    """
    model.eval()
    model.to(device)
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            # Top-k predicted class indices per sample
            topk_preds = outputs.topk(k, dim=1).indices  # (B, k)
            labels_expanded = labels.unsqueeze(1).expand_as(topk_preds)
            correct += (topk_preds == labels_expanded).any(dim=1).sum().item()
            total += labels.size(0)

    return correct / total
