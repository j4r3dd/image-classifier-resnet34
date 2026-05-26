"""
train.py — Entry-point training script.

Usage:
    python train.py
    python train.py --epochs 30 --lr 0.0005 --batch-size 32

The script will:
  1. Download CIFAR-10 to ./data/ (if not already present)
  2. Build the ResNet-34 transfer learning model
  3. Train for the specified number of epochs
  4. Save the best and last checkpoints to ./models/
  5. Run final evaluation on the test set
  6. Print a full report
"""

import argparse
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

import config
from src.dataset import get_dataloaders, get_dataset_stats
from src.model import build_model, count_parameters
from src.train import train
from src.evaluate import evaluate_model, print_evaluation_report, compute_top_k_accuracy


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train ResNet-34 on CIFAR-10 with transfer learning."
    )
    parser.add_argument("--epochs",     type=int,   default=config.EPOCHS,        help="Number of training epochs")
    parser.add_argument("--lr",         type=float, default=config.LEARNING_RATE,  help="Initial learning rate")
    parser.add_argument("--batch-size", type=int,   default=config.BATCH_SIZE,     help="Batch size")
    parser.add_argument("--val-split",  type=float, default=0.1,                  help="Fraction of training data for validation")
    parser.add_argument("--no-pretrained", action="store_true",                   help="Train from scratch (no ImageNet weights)")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Dataset info ──────────────────────────────────────
    stats = get_dataset_stats()
    print("\n" + "=" * 65)
    print(f"  Dataset : {stats['name']}")
    print(f"  Classes : {stats['num_classes']} → {stats['class_names']}")
    print(f"  Image   : {stats['image_size']}×{stats['image_size']}px (resized from 32×32)")
    print("=" * 65)

    # ── DataLoaders ───────────────────────────────────────
    loaders = get_dataloaders(
        batch_size=args.batch_size,
        val_split=args.val_split,
    )

    # ── Model ─────────────────────────────────────────────
    model = build_model(
        num_classes=config.NUM_CLASSES,
        pretrained=not args.no_pretrained,
    )
    param_info = count_parameters(model)
    print(f"\n  Model   : ResNet-34 (fine-tuned)")
    print(f"  Params  : {param_info['total']:,} total | "
          f"{param_info['trainable']:,} trainable ({param_info['trainable_pct']}%)")
    print(f"  Frozen  : {param_info['frozen']:,} parameters\n")

    # ── Train ─────────────────────────────────────────────
    history = train(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        epochs=args.epochs,
        lr=args.lr,
        device=config.DEVICE,
    )

    # ── Final test evaluation ─────────────────────────────
    print("\n[Evaluating on test set...]")
    from src.model import load_checkpoint
    model, _ = load_checkpoint(model, str(config.BEST_MODEL_PATH))

    results = evaluate_model(model, loaders["test"])
    print_evaluation_report(results)

    top3_acc = compute_top_k_accuracy(model, loaders["test"], k=3)
    print(f"  Top-3 Accuracy: {top3_acc:.4f} ({top3_acc*100:.2f}%)\n")

    print(f"  Training log: {config.TRAIN_LOG_CSV}")
    print(f"  Best model  : {config.BEST_MODEL_PATH}\n")


if __name__ == "__main__":
    main()
