# Document Extraction API -- serving image
FROM python:3.11-slim

# tesseract-ocr is needed for the raw-image OCR fallback in app.py
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY evaluation/ ./evaluation/
COPY serving/ ./serving/

# The fine-tuned model checkpoint is mounted at runtime rather than baked
# into the image -- keeps the image small and lets you swap checkpoints
# without rebuilding. Mount your checkpoints/layoutlmv3-sroie/final
# directory to /app/model at `docker run` time, e.g.:
#   docker run -p 8000:8000 -v $(pwd)/checkpoints/layoutlmv3-sroie/final:/app/model doc-extraction-api
ENV MODEL_DIR=/app/model

EXPOSE 8000

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
