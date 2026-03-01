# ── Python ──────────────────────────────────────
FROM python:3.11-slim AS backend

WORKDIR /app

# Install system deps needed by some ML wheels
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

# Install Python deps first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src/ src/
COPY app.py ingest.py ./
COPY .env.example .env

# Create data / store directories
RUN mkdir -p data/raw data/processed vector_store/faiss_index

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
