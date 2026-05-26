"""
app/model.py
Model loading and single-image inference logic for the FastAPI app.
Loads the best checkpoint once at startup and exposes a predict() function.
"""

import torch
import torch.nn.functional as F
from PIL import Image
import io
from typing import Union
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from src.model import build_model, load_checkpoint
from src.dataset import get_inference_transforms


class ImageClassifier:
    """
    Wraps the trained ResNet-34 model for production inference.
    Designed to be instantiated once and reused across API requests.
    """

    def __init__(self, checkpoint_path: str = str(config.BEST_MODEL_PATH)):
        self.device = config.DEVICE
        self.class_names = config.CLASS_NAMES
        self.transform = get_inference_transforms()
        self.model = self._load_model(checkpoint_path)

    def _load_model(self, checkpoint_path: str) -> torch.nn.Module:
        """Build architecture and load saved weights."""
        model = build_model(
            num_classes=config.NUM_CLASSES,
            pretrained=False,     # We load our fine-tuned weights
            freeze_backbone=False,
        )

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"No model checkpoint found at '{checkpoint_path}'.\n"
                f"Please run `python train.py` first to train the model."
            )

        model, _ = load_checkpoint(model, checkpoint_path, device=self.device)
        model.eval()
        model.to(self.device)
        print(f"[App] Model loaded on device: {self.device}")
        return model

    def predict(
        self,
        image_bytes: bytes,
        top_k: int = config.TOP_K,
    ) -> list[dict]:
        """
        Run inference on a raw image (bytes from HTTP upload).

        Args:
            image_bytes: Raw bytes of the uploaded image file.
            top_k:       Number of top predictions to return.

        Returns:
            List of dicts: [{"class": str, "confidence": float}, ...]
            Sorted by confidence descending.
        """
        # Decode bytes → PIL image → RGB
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Apply transforms → tensor → batch dimension
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probabilities = F.softmax(logits, dim=1).squeeze(0)

        # Get top-k
        top_probs, top_indices = probabilities.topk(k=min(top_k, len(self.class_names)))

        results = [
            {
                "class": self.class_names[idx.item()],
                "confidence": round(prob.item(), 6),
                "confidence_pct": round(prob.item() * 100, 2),
            }
            for prob, idx in zip(top_probs, top_indices)
        ]

        return results


# Module-level singleton — instantiated once when the app starts
_classifier: Union[ImageClassifier, None] = None


def get_classifier() -> ImageClassifier:
    """Return the module-level classifier singleton (lazy init)."""
    global _classifier
    if _classifier is None:
        _classifier = ImageClassifier()
    return _classifier
