FROM python:3.14.2-slim

WORKDIR /app
ENV PYTHONPATH=/app/src
ENV FRAUD_MODEL_DIR=/app/model
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-serving.txt .
RUN python -m pip install --no-cache-dir -r requirements-serving.txt
COPY src/ ./src/
ARG MODEL_DIR=artifacts/serving
COPY ${MODEL_DIR}/ ./model/

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "fraud_detection.api:app", "--host", "0.0.0.0", "--port", "8000"]
