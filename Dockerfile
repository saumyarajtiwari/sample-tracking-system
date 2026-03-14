# ── Base image ────────────────────────────────────────────────────────────────
# Using Python 3.12 slim to keep the image size small
FROM python:3.12-slim

# ── Metadata ──────────────────────────────────────────────────────────────────
LABEL maintainer="Saumyaraj Tiwari <tiwarisaumyaraj@gmail.com>"
LABEL description="Sample Tracking System — AI Laboratory Intelligence Platform"
LABEL version="1.0.0"

# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Install dependencies ──────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project files ────────────────────────────────────────────────────────
COPY src/       ./src/
COPY api/       ./api/
COPY models/    ./models/
COPY data/      ./data/

# ── Generate data and train models at build time ──────────────────────────────
# This means the container ships with trained models ready to serve
RUN python src/generate_data.py
RUN python src/train_model.py

# ── Expose API port ───────────────────────────────────────────────────────────
EXPOSE 8001

# ── Start the FastAPI server ──────────────────────────────────────────────────
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8001"]
