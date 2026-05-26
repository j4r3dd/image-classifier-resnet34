"""
src/train.py
Training loop for the ResNet-34 CIFAR-10 classifier.

Features:
  - AdamW optimizer with cosine annealing LR schedule
  - Per-epoch train/val metrics logging
  - Best model checkpoint saving (by val accuracy)
  - CSV training log
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import time
import csv
from pathlib import Path
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from src.model import save_checkpoint


# ─────────────────────────────────────────────
# Epoch helpers
# ─────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> tuple[float, float]:
    """Run one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if (batch_idx + 1) % 50 == 0:
            batch_acc = (preds == labels).float().mean().item()
            print(f"    Batch [{batch_idx+1}/{len(loader)}] "
                  f"loss={loss.item():.4f} acc={batch_acc:.4f}")

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float]:
    """Evaluate the model on a DataLoader. Returns (avg_loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


# ─────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────

def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = config.EPOCHS,
    lr: float = config.LEARNING_RATE,
    weight_decay: float = config.WEIGHT_DECAY,
    device: str = config.DEVICE,
    best_model_path: str = str(config.BEST_MODEL_PATH),
    last_model_path: str = str(config.LAST_MODEL_PATH),
    log_csv_path: str = str(config.TRAIN_LOG_CSV),
) -> dict:
    """
    Full training loop.

    Args:
        model:            The PyTorch model to train.
        train_loader:     DataLoader for training data.
        val_loader:       DataLoader for validation data.
        epochs:           Number of epochs.
        lr:               Initial learning rate.
        weight_decay:     L2 regularization weight.
        device:           'cpu' or 'cuda'.
        best_model_path:  Where to save the best checkpoint.
        last_model_path:  Where to save the last checkpoint.
        log_csv_path:     Path to write training metrics CSV.

    Returns:
        dict: History of train/val loss and accuracy per epoch.
    """
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.LR_T_MAX, eta_min=1e-6)

    # CSV logging
    log_path = Path(log_csv_path)
    log_path.parent.mkdir(exist_ok=True)
    csv_file = open(log_path, "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time_s"
    ])
    writer.writeheader()

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "lr": [],
    }
    best_val_acc = 0.0

    print("=" * 65)
    print(f"  Training ResNet-34 on {config.DATASET_NAME} | {epochs} epochs")
    print(f"  Device: {device} | Batch size: {config.BATCH_SIZE}")
    print(f"  Optimizer: AdamW | LR: {lr} | Scheduler: CosineAnnealingLR")
    print("=" * 65)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        current_lr = scheduler.get_last_lr()[0] if epoch > 1 else lr

        print(f"\nEpoch [{epoch}/{epochs}]  LR={current_lr:.6f}")
        print("-" * 50)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        epoch_time = time.time() - t0

        # Log
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        writer.writerow({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr": round(current_lr, 8),
            "epoch_time_s": round(epoch_time, 1),
        })
        csv_file.flush()

        print(f"  Train Loss={train_loss:.4f} | Train Acc={train_acc:.4f}")
        print(f"  Val   Loss={val_loss:.4f}  | Val   Acc={val_acc:.4f}")
        print(f"  Time: {epoch_time:.1f}s")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, best_model_path, epoch, val_acc,
                            optimizer_state=optimizer.state_dict())
            print(f"  ★ New best! Val Acc={val_acc:.4f}")

    # Save last model
    save_checkpoint(model, last_model_path, epochs, val_acc,
                    optimizer_state=optimizer.state_dict())

    csv_file.close()

    print("\n" + "=" * 65)
    print(f"  Training complete. Best Val Acc: {best_val_acc:.4f}")
    print(f"  Best model saved to: {best_model_path}")
    print(f"  Training log saved to: {log_csv_path}")
    print("=" * 65)

    history["best_val_acc"] = best_val_acc
    return history
