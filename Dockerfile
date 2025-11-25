FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python packages with timeout and retries
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt \
    --default-timeout=100

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p models/versions drift_logs mlruns data data_drifted

# Expose ports
EXPOSE 8081 5000 8501

# Default command
CMD ["python", "mlops/server_with_mlflow.py"]