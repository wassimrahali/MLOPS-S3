
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Copy API dependencies
COPY requirements-api.txt .

# Install Python dependencies with longer timeout and retries
RUN pip install --retries 20 --timeout 1000 -r requirements-api.txt

# Copy application files and trained model
COPY main.py model_pipeline.py classifier.joblib ./

# Expose FastAPI port
EXPOSE 8000

# Start FastAPI application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
