# Multi-stage Dockerfile for IELTS Writing Grader & Feedback API (v2)
# ONNX investigation note: Converting all-mpnet-base-v2 to ONNX reduces runtime torch footprint
# but adds optimum/onnx build tooling and requires strict mean-pooled chunk parity verification.
# We separate the encoder pre-cache stage (`encoder`) from the runtime API stage (`api`) while
# keeping CPU torch + sentence-transformers for exact numerical parity with CV/test evaluation.

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Stage 1: Encoder stage (pre-caches all-mpnet-base-v2 locally)
FROM base AS encoder
RUN python -c "from sentence_transformers import SentenceTransformer; m = SentenceTransformer('sentence-transformers/all-mpnet-base-v2'); m.save('/app/local_mpnet_model')"

# Stage 2: API runtime stage (FastAPI + trained model artifact + calibrated checker)
FROM base AS api
COPY --from=encoder /app/local_mpnet_model /app/local_mpnet_model
COPY model.py checks.py feedback.py db.py backend.py data.csv test_ids.csv ./
RUN python checks.py calibrate data.csv && python model.py data.csv
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "backend:app", "--host", "0.0.0.0", "--port", "8000"]
