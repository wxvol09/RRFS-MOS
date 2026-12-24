# Cloud Run Job-ready Dockerfile for future GCP deployment
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libeccodes0 \
    libeccodes-tools \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config/ ./config/
COPY pipeline/ ./pipeline/

ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "pipeline.run_pipeline"]
