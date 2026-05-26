# 🧠 Image Classifier — ResNet-34 on CIFAR-10

A production-ready image classification project using **transfer learning** on a pretrained **ResNet-34** backbone, fine-tuned on **CIFAR-10**. Wrapped in a **FastAPI** application with a beautiful web UI.

![Web UI Screenshot](docs/screenshot.png)

---

## 📁 Project Structure

```
Image_Classif/
├── data/                      # CIFAR-10 auto-downloaded here
├── models/                    # Saved checkpoints (best_model.pth)
├── logs/                      # Training CSV + notebook plots
├── notebooks/
│   └── exploration.ipynb      # EDA, training curves, confusion matrix
├── app/
│   ├── main.py                # FastAPI app
│   ├── model.py               # Inference wrapper
│   └── static/
│       └── index.html         # Web UI
├── src/
│   ├── dataset.py             # CIFAR-10 data pipeline + augmentation
│   ├── model.py               # ResNet-34 architecture
│   ├── train.py               # Training loop
│   └── evaluate.py            # Metrics & confusion matrix
├── config.py                  # All hyperparameters & paths
├── train.py                   # Entry-point script
├── Dockerfile
├── requirements.txt
└── environment.yml
```

---

## ⚡ Quick Start

### Option A — pip

```bash
pip install -r requirements.txt
```

### Option B — conda (recommended)

```bash
conda env create -f environment.yml
conda activate image-classif
```

---

## 🏋️ Train the Model

```bash
python train.py
```

**Optional arguments:**

| Argument | Default | Description |
|---|---|---|
| `--epochs` | 20 | Number of training epochs |
| `--lr` | 0.001 | Initial learning rate |
| `--batch-size` | 64 | Batch size |
| `--val-split` | 0.1 | Validation fraction |
| `--no-pretrained` | — | Train from scratch |

**Example:**
```bash
python train.py --epochs 30 --lr 0.0005
```

Training output:
- Best model → `models/best_model.pth`
- Last model → `models/last_model.pth`
- Training log → `logs/training_log.csv`

> ⏱️ **CPU training time**: ~2–5 hours for 20 epochs on CIFAR-10 with ResNet-34.
> You can reduce epochs for a quick test: `python train.py --epochs 2`

---

## 🚀 Start the API Server

```bash
uvicorn app.main:app --reload
```

Then open your browser at **[http://localhost:8000](http://localhost:8000)**.

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Web UI |
| `POST` | `/predict` | Upload image → top-3 predictions |
| `GET` | `/health` | Health check |
| `GET` | `/classes` | List all 10 class names |
| `GET` | `/docs` | Swagger UI (interactive) |

### `/predict` — Example

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@my_image.jpg"
```

**Response:**
```json
{
  "filename": "my_image.jpg",
  "predictions": [
    {"class": "cat",  "confidence": 0.923, "confidence_pct": 92.3},
    {"class": "dog",  "confidence": 0.051, "confidence_pct": 5.1},
    {"class": "deer", "confidence": 0.018, "confidence_pct": 1.8}
  ],
  "top_prediction": "cat",
  "inference_time_ms": 42.3
}
```

---

## 🐳 Docker

```bash
# Build
docker build -t image-classif .

# Run (mount models/ so the container uses your trained weights)
docker run -p 8000:8000 -v ${PWD}/models:/app/models image-classif
```

---

## 📓 Jupyter Notebook

```bash
jupyter notebook notebooks/exploration.ipynb
```

Covers:
- Sample images from each class
- ResNet-34 parameter breakdown
- Training loss / accuracy curves
- Confusion matrix heatmap
- Per-class accuracy chart
- Live inference demo

---

## 🏗️ Model Architecture

| Component | Detail |
|---|---|
| Backbone | ResNet-34 pretrained on ImageNet |
| Fine-tuned layers | `layer3`, `layer4`, `fc` |
| Frozen layers | `layer1`, `layer2` |
| Output head | `Dropout(0.3)` → `Linear(512 → 10)` |
| Input size | 224 × 224 (resized from CIFAR-10's 32×32) |

---

## 📊 Data Augmentation Pipeline

**Training:**
- Resize to 224×224
- Random horizontal flip (p=0.5)
- Random rotation (±15°)
- Color jitter (brightness, contrast, saturation, hue)
- Random erasing (p=0.2)
- Normalize (ImageNet mean/std)

**Validation / Inference:**
- Resize to 224×224
- Normalize (ImageNet mean/std)

---

## 🏷️ CIFAR-10 Classes

`airplane` · `automobile` · `bird` · `cat` · `deer` · `dog` · `frog` · `horse` · `ship` · `truck`

---

## 📄 License

MIT
