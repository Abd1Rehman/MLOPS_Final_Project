# File: src/federated_client.py

import os
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
import flwr as fl

from src.data_processing import load_air_quality, load_weather, load_wearable, preprocess_node
from src.model import build_model
from src.config import ALL_FEATURES, INPUT_DIM
from src.drift_detector import DriftDetector, compute_baseline_stats

# ------------------------------
# Get node folder from command line
# ------------------------------
if len(sys.argv) < 2:
    print("Usage: python -m src.federated_client <node_folder>")
    sys.exit(1)

NODE_FOLDER = sys.argv[1]
print(f"\n{'='*60}")
print(f"🚀 Starting Federated Learning Client")
print(f"   Node: {NODE_FOLDER}")
print(f"{'='*60}")

NODE_DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", NODE_FOLDER)

# ------------------------------
# Load and preprocess node data
# ------------------------------
def load_node_data(folder_path):
    """Load and preprocess data from the node folder"""
    dfs = []
    
    for file in os.listdir(folder_path):
        if file.endswith(".csv") or file.endswith(".xlsx"):
            full_path = os.path.join(folder_path, file)
            print(f"📂 Loading file: {file}")
            
            # Load based on file name
            # IMPORTANT: normalize=False to preserve drift!
            if "air" in file.lower():
                df = load_air_quality(full_path)
                df = preprocess_node(df, node_type="air_quality", normalize=False)
            elif "weather" in file.lower():
                df = load_weather(full_path)
                df = preprocess_node(df, node_type="weather", normalize=False)
            else:
                df = load_wearable(full_path)
                df = preprocess_node(df, node_type="wearable", normalize=False)
            
            dfs.append(df)
    
    if not dfs:
        raise ValueError(f"No valid data files found in {folder_path}")

    # Concatenate all data vertically
    df = pd.concat(dfs, axis=0, ignore_index=True)

    # Ensure dataframe has exactly ALL_FEATURES columns in the correct order
    df = df.reindex(columns=ALL_FEATURES, fill_value=0)
    
    print(f"✅ Loaded {len(df)} samples with {df.shape[1]} features")

    return df

# ------------------------------
# PHASE 1: Load BASELINE (training) data
# ------------------------------
print(f"\n{'='*60}")
print("📚 PHASE 1: Loading BASELINE (Training) Data")
print(f"   Path: {NODE_DATA_PATH}")
print(f"{'='*60}")
df_baseline = load_node_data(NODE_DATA_PATH)
x_train = df_baseline.values
y_train = np.random.randint(0, 2, size=len(df_baseline))

print(f"\n📊 Training Data Summary:")
print(f"   Samples: {len(x_train)}")
print(f"   Features: {x_train.shape[1]}")
print(f"   Labels: {len(y_train)}")

# ------------------------------
# Compute baseline stats for drift detection
# ------------------------------
print(f"\n📐 Computing baseline statistics for drift detection...")
baseline_stats = compute_baseline_stats(df_baseline)
drift_detector = DriftDetector(
    baseline_stats=baseline_stats, 
    threshold=0.15,
    log_dir=f"drift_logs/{NODE_FOLDER}"
)
print(f"✅ Drift detector initialized (threshold: 0.15)")

# ------------------------------
# PHASE 2: Try to load DRIFTED data (for testing drift)
# ------------------------------
DRIFTED_DATA_PATH = NODE_DATA_PATH.replace("data", "data_drifted")
use_drifted_data = False
x_test = None
y_test = None
df_drifted = None

print(f"\n{'='*60}")
print("🔬 PHASE 2: Looking for DRIFTED (Test) Data")
print(f"   Path: {DRIFTED_DATA_PATH}")
print(f"{'='*60}")

if os.path.exists(DRIFTED_DATA_PATH):
    try:
        df_drifted = load_node_data(DRIFTED_DATA_PATH)
        x_test = df_drifted.values
        y_test = np.random.randint(0, 2, size=len(df_drifted))
        use_drifted_data = True
        
        print(f"\n✅ DRIFTED DATA FOUND!")
        print(f"   Samples: {len(x_test)}")
        print(f"   Features: {x_test.shape[1]}")
        print(f"   🔍 Drift detection ENABLED")
        
    except Exception as e:
        print(f"⚠️  Could not load drifted data: {e}")
        print(f"   Falling back to baseline data for evaluation")
else:
    print(f"\n⚠️  NO DRIFTED DATA FOUND")
    print(f"\n📝 To enable drift detection:")
    print(f"   1. Run: python simulate_drift.py")
    print(f"   2. This will create: {DRIFTED_DATA_PATH}")
    print(f"\n   For now, using baseline data (NO DRIFT will be detected)")

# ------------------------------
# Build model
# ------------------------------
print(f"\n{'='*60}")
print(f"🧠 Building Neural Network Model")
print(f"{'='*60}")
model = build_model(input_dim=INPUT_DIM)
print(f"✅ Model built successfully")
print(f"   Input dimension: {INPUT_DIM}")
print(f"   Architecture: Dense(64) → Dense(32) → Dense(1)")

# ------------------------------
# Track current round number
# ------------------------------
current_round = 0

# ------------------------------
# Flower client class with drift tracking
# ------------------------------
class FLClient(fl.client.NumPyClient):
    """Federated Learning Client with Two-Phase Drift Detection"""
    
    def get_parameters(self, config=None):
        """Return current model parameters"""
        return model.get_weights()

    def fit(self, parameters, config=None):
        """Train model with provided parameters"""
        global current_round
        current_round += 1
        
        print(f"\n{'='*60}")
        print(f"🔄 ROUND {current_round} - LOCAL TRAINING")
        print(f"{'='*60}")
        
        # Set global model weights
        model.set_weights(parameters)
        print(f"✅ Received global model parameters from server")
        
        # ------------------------------
        # Train on BASELINE data
        # ------------------------------
        print(f"\n🏋️  Training on BASELINE data...")
        print(f"   Samples: {len(x_train)}")
        print(f"   Epochs: 1")
        print(f"   Batch size: 32")
        
        history = model.fit(
            x_train, 
            y_train, 
            epochs=1, 
            batch_size=32, 
            verbose=0
        )
        
        loss = history.history['loss'][0]
        acc = history.history['accuracy'][0]
        
        print(f"\n✅ Training complete!")
        print(f"   Loss: {loss:.4f}")
        print(f"   Accuracy: {acc:.4f} ({acc*100:.2f}%)")
        
        # Return updated weights
        return model.get_weights(), len(x_train), {
            "train_loss": float(loss), 
            "train_accuracy": float(acc),
            "drift_detected": 0.0,  # No drift during training
            "max_drift": 0.0,
            "avg_drift": 0.0
        }

    def evaluate(self, parameters, config=None):
        """Evaluate model and detect drift on NEW data"""
        print(f"\n{'='*60}")
        print(f"📊 ROUND {current_round} - EVALUATION & DRIFT DETECTION")
        print(f"{'='*60}")
        
        # Set global model weights
        model.set_weights(parameters)
        print(f"✅ Received global model parameters from server")
        
        # ------------------------------
        # Use DRIFTED data if available, otherwise baseline
        # ------------------------------
        if use_drifted_data:
            eval_data = x_test
            eval_labels = y_test
            df_to_check = df_drifted
            data_type = "DRIFTED"
            print(f"\n🔬 Evaluating on DRIFTED data...")
        else:
            eval_data = x_train
            eval_labels = y_train
            df_to_check = df_baseline
            data_type = "BASELINE"
            print(f"\n📊 Evaluating on BASELINE data...")
        
        print(f"   Data type: {data_type}")
        print(f"   Samples: {len(eval_data)}")
        
        # Evaluate model
        loss, acc = model.evaluate(eval_data, eval_labels, verbose=0)
        
        print(f"\n✅ Evaluation complete!")
        print(f"   Loss: {loss:.4f}")
        print(f"   Accuracy: {acc:.4f} ({acc*100:.2f}%)")
        
        # ------------------------------
        # Detect drift
        # ------------------------------
        print(f"\n🔍 Running drift detection...")
        drift_detected, drift_report = drift_detector.detect(
            df=df_to_check, 
            node_name=NODE_FOLDER,
            round_num=current_round
        )
        
        # Return evaluation metrics
        return float(loss), len(eval_data), {
            "accuracy": float(acc),
            "drift_detected": float(drift_detected),
            "max_drift": float(drift_report["max_drift"]),
            "avg_drift": float(drift_report["avg_drift"])
        }

# ------------------------------
# Start Federated Learning Client
# ------------------------------
if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"🔗 CONNECTING TO FEDERATED SERVER")
    print(f"{'='*60}")
    
    # Get server address from environment variable (for Docker) or default to localhost
    server_address = os.getenv("SERVER_ADDRESS", "localhost:8081")
    
    print(f"   Server address: {server_address}")
    print(f"   Node name: {NODE_FOLDER}")
    print(f"   Training samples: {len(x_train)}")
    
    if use_drifted_data:
        print(f"   Test samples: {len(x_test)} (drifted)")
        print(f"   Drift detection: ✅ ENABLED")
    else:
        print(f"   Test samples: {len(x_train)} (baseline)")
        print(f"   Drift detection: ⚠️  DISABLED (no drifted data)")
    
    print(f"   Input features: {INPUT_DIM}")
    print(f"{'='*60}")
    
    # Create and start client
    client = FLClient()
    
    try:
        fl.client.start_client(
            server_address=server_address, 
            client=client.to_client()
        )
    except KeyboardInterrupt:
        print(f"\n\n⚠️  Client stopped by user")
    except Exception as e:
        print(f"\n\n❌ Client error: {e}")
    
    # Save drift history when client disconnects
    print(f"\n{'='*60}")
    print(f"💾 Saving drift history...")
    print(f"{'='*60}")
    drift_detector.save_drift_history(f"{NODE_FOLDER}_drift_history.csv")
    
    print(f"\n{'='*60}")
    print(f"✅ CLIENT DISCONNECTED SUCCESSFULLY")
    print(f"{'='*60}")
    print(f"   Node: {NODE_FOLDER}")
    
    if use_drifted_data:
        print(f"   📊 Drift logs saved in: drift_logs/{NODE_FOLDER}/")
        print(f"   📄 View detailed reports: drift_logs/{NODE_FOLDER}/*.json")
        print(f"   📈 View history: drift_logs/{NODE_FOLDER}/{NODE_FOLDER}_drift_history.csv")
    else:
        print(f"   ⚠️  No drift detected (using baseline data)")
    
    print(f"{'='*60}\n")