"""
app/main.py
FastAPI application for image classification inference.

Endpoints:
  GET  /          → Serves the web UI (index.html)
  POST /predict   → Accepts image upload, returns top-3 predictions
  GET  /health    → Health check
  GET  /classes   → List all class names
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import time
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from app.model import get_classifier

# ─────────────────────────────────────────────
# Lifespan: load model at startup
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once when the server starts."""
    print("[Startup] Loading model...")
    try:
        get_classifier()
        print("[Startup] Model ready ✓")
    except FileNotFoundError as e:
        print(f"[Startup] WARNING: {e}")
        print("[Startup] Server is running but /predict will fail until model is trained.")
    yield
    print("[Shutdown] Server stopped.")


# ─────────────────────────────────────────────
# App setup
# ─────────────────────────────────────────────

app = FastAPI(
    title="Image Classifier API",
    description=(
        "ResNet-34 transfer learning model fine-tuned on CIFAR-10. "
        "Upload an image and receive top-3 class predictions with confidence scores."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (index.html) from app/static/
static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, tags=["UI"])
async def root():
    """Serve the web UI."""
    index_path = os.path.join(static_dir, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/health", tags=["System"])
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model": config.MODEL_NAME,
        "dataset": config.DATASET_NAME,
        "num_classes": config.NUM_CLASSES,
        "device": config.DEVICE,
    }


@app.get("/classes", tags=["Model"])
async def list_classes():
    """Return all class names the model can predict."""
    return {
        "num_classes": config.NUM_CLASSES,
        "classes": config.CLASS_NAMES,
    }


@app.post("/predict", tags=["Model"])
async def predict(file: UploadFile = File(...)):
    """
    Classify an uploaded image.

    - **file**: Image file (JPEG, PNG, GIF, BMP, WEBP supported)

    Returns:
    ```json
    {
      "filename": "cat.jpg",
      "predictions": [
        {"class": "cat", "confidence": 0.923, "confidence_pct": 92.3},
        {"class": "dog", "confidence": 0.051, "confidence_pct": 5.1},
        {"class": "deer","confidence": 0.018, "confidence_pct": 1.8}
      ],
      "top_prediction": "cat",
      "inference_time_ms": 42.3
    }
    ```
    """
    # Validate file type
    allowed_types = {"image/jpeg", "image/png", "image/gif", "image/bmp", "image/webp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. "
                   f"Allowed: {', '.join(allowed_types)}"
        )

    # Read image bytes
    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Run inference
    try:
        classifier = get_classifier()
        t0 = time.perf_counter()
        predictions = classifier.predict(image_bytes, top_k=config.TOP_K)
        inference_time_ms = round((time.perf_counter() - t0) * 1000, 2)
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference error: {str(e)}"
        )

    return JSONResponse(content={
        "filename": file.filename,
        "predictions": predictions,
        "top_prediction": predictions[0]["class"] if predictions else None,
        "inference_time_ms": inference_time_ms,
    })
