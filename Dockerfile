# ─────────────────────────────────────────────────────────────
# Dockerfile for the Image Classifier FastAPI app
# Build:   docker build -t image-classif .
# Run:     docker run -p 8000:8000 -v $(pwd)/models:/app/models image-classif
# ─────────────────────────────────────────────────────────────

FROM python:3.10-slim

LABEL maintainer="image-classif"
LABEL description="ResNet-34 CIFAR-10 classifier — FastAPI inference server"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY config.py .
COPY app/ ./app/
COPY src/ ./src/

# Create necessary directories
RUN mkdir -p data models logs

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Run the API server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
