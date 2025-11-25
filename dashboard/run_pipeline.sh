#!/bin/bash

# 1. Prepare drifted datasets
echo "Simulating data drift..."
python simulate_drift.py

# 2. Build Docker images
echo "Building Docker containers..."
docker-compose build

# 3. Start federated server and clients
echo "Starting federated server and clients..."
docker-compose up -d

# 4. Wait for server and clients to finish some rounds
echo "Waiting for training rounds to complete (30s)..."
sleep 30

# 5. Generate drift visualization
echo "Visualizing drift..."
python visualize_drift.py

# 6. Open MLflow UI (optional)
echo "MLflow UI available at http://localhost:5000"

# 7. Open Streamlit Dashboard (optional)
echo "Streamlit dashboard available at http://localhost:8501"

echo "✅ Pipeline run complete!"
