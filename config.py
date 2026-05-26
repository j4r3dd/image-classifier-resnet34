"""
config.py
Centralized configuration for the image classification project.
All hyperparameters, paths, and constants are defined here.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.resolve()
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
LOGS_DIR = ROOT_DIR / "logs"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# Best model checkpoint path
BEST_MODEL_PATH = MODELS_DIR / "best_model.pth"
LAST_MODEL_PATH = MODELS_DIR / "last_model.pth"

# Training log CSV
TRAIN_LOG_CSV = LOGS_DIR / "training_log.csv"

# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────
DATASET_NAME = "CIFAR-10"
NUM_CLASSES = 10
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ─────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────
MODEL_NAME = "resnet34"
PRETRAINED = True          # Use ImageNet pretrained weights
FREEZE_BACKBONE = True     # Freeze early layers, only fine-tune last blocks
UNFREEZE_LAYERS = ["fc"]  # Layers to unfreeze for fine-tuning

# ─────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────
EPOCHS = 20
BATCH_SIZE = 64
NUM_WORKERS = 0            # Set to 0 for Windows compatibility
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LR_T_MAX = EPOCHS          # CosineAnnealingLR period

# ─────────────────────────────────────────────
# Image preprocessing
# ─────────────────────────────────────────────
# ImageNet normalization statistics (used because backbone is ImageNet-pretrained)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
IMAGE_SIZE = 128            # Reduced for faster CPU training (ResNet supports any size)

# CIFAR-10 native resolution (for reference)
CIFAR_SIZE = 32

# ─────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────
DEVICE = "cpu"             # CPU-only mode

# ─────────────────────────────────────────────
# API
# ─────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
TOP_K = 3                  # Return top-3 predictions
