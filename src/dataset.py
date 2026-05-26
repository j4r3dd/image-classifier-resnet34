"""
src/dataset.py
CIFAR-10 data loading and augmentation pipeline using torchvision transforms.
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ─────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────

def get_train_transforms() -> transforms.Compose:
    """
    Training augmentation pipeline.
    Applies random flips, crops, color jitter, and resizes to 224x224
    before normalizing with ImageNet statistics.
    """
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3,
            hue=0.1
        ),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        transforms.Normalize(
            mean=config.IMAGENET_MEAN,
            std=config.IMAGENET_STD
        ),
    ])


def get_val_transforms() -> transforms.Compose:
    """
    Validation / test transform pipeline.
    Only resizes and normalizes — no augmentation.
    """
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.IMAGENET_MEAN,
            std=config.IMAGENET_STD
        ),
    ])


def get_inference_transforms() -> transforms.Compose:
    """
    Transform for single-image inference (API use).
    Handles PIL images, resizes, and normalizes.
    """
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config.IMAGENET_MEAN,
            std=config.IMAGENET_STD
        ),
    ])


# ─────────────────────────────────────────────
# Dataset Loaders
# ─────────────────────────────────────────────

def get_dataloaders(
    data_dir: str = str(config.DATA_DIR),
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    val_split: float = 0.1,
) -> dict:
    """
    Download CIFAR-10 (if needed) and return train / val / test DataLoaders.

    Args:
        data_dir:    Directory to store the dataset.
        batch_size:  Samples per batch.
        num_workers: Dataloader worker processes.
        val_split:   Fraction of training data to use for validation.

    Returns:
        dict with keys 'train', 'val', 'test' mapping to DataLoader objects.
    """
    train_val_dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=True,
        transform=get_train_transforms(),
    )

    test_dataset = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=get_val_transforms(),
    )

    # Split train into train + val
    total = len(train_val_dataset)
    val_size = int(total * val_split)
    train_size = total - val_size

    train_dataset, val_dataset = random_split(
        train_val_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    # Val dataset should use val transforms, not train augmentation
    # We achieve this by wrapping with a different transform
    val_dataset.dataset = datasets.CIFAR10(
        root=data_dir,
        train=True,
        download=False,
        transform=get_val_transforms(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    print(f"[Dataset] Train: {train_size} | Val: {val_size} | Test: {len(test_dataset)}")
    print(f"[Dataset] Classes: {config.CLASS_NAMES}")

    return {"train": train_loader, "val": val_loader, "test": test_loader}


def get_dataset_stats() -> dict:
    """Return basic dataset statistics for reporting."""
    return {
        "name": config.DATASET_NAME,
        "num_classes": config.NUM_CLASSES,
        "class_names": config.CLASS_NAMES,
        "image_size": config.IMAGE_SIZE,
        "train_samples": 45000,
        "val_samples": 5000,
        "test_samples": 10000,
    }
