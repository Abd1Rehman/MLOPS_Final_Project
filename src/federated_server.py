# File: src/federated_server.py

import flwr as fl
from flwr.common import parameters_to_ndarrays
from src.model import build_model
from src.config import INPUT_DIM

# -----------------------------
# Build global model
# -----------------------------
global_model = build_model(input_dim=INPUT_DIM)

# -----------------------------
# Save global model
# -----------------------------
def save_global_model(weights):
    """Save the aggregated global model to disk"""
    global_model.set_weights(weights)
    path = "global_model.h5"
    global_model.save(path)
    print(f"✅ Saved global model to {path}")

# -----------------------------
# Custom FedAvg strategy with drift detection
# -----------------------------
class CustomStrategy(fl.server.strategy.FedAvg):
    """Custom Federated Averaging strategy with drift detection and metrics display"""
    
    def aggregate_fit(self, server_round, results, failures):
        """Aggregate model weights from clients and check for drift during training"""
        
        # Extract metrics from results
        metrics_list = []
        drift_clients = []
        
        for client_proxy, fit_res in results:
            # Safely access metrics
            metrics = fit_res.metrics if fit_res.metrics else {}
            metrics_list.append(metrics)
            
            # Check for drift
            if metrics.get("drift_detected", 0) > 0:
                drift_clients.append(str(client_proxy.cid))
        
        # Calculate average metrics
        if metrics_list:
            avg_loss = sum(m.get("train_loss", 0) for m in metrics_list) / len(metrics_list)
            avg_acc = sum(m.get("train_accuracy", 0) for m in metrics_list) / len(metrics_list)
        else:
            avg_loss = 0
            avg_acc = 0
        
        # Display training results
        print(f"\n{'='*60}")
        print(f"📊 Round {server_round} - Training Aggregation")
        print(f"   Average Loss: {avg_loss:.4f}")
        print(f"   Average Accuracy: {avg_acc:.4f} ({avg_acc*100:.2f}%)")
        
        if drift_clients:
            print(f"   ⚠️  Drift detected on clients: {', '.join(drift_clients)}")
        else:
            print(f"   ✅ No drift detected")
        print(f"{'='*60}\n")
        
        # Call parent class to perform FedAvg aggregation
        aggregated = super().aggregate_fit(server_round, results, failures)
        
        # Save global model after aggregation (only if aggregation succeeded)
        if aggregated is not None:
            parameters, _ = aggregated
            # Check if parameters is not None before converting
            if parameters is not None:
                weights = parameters_to_ndarrays(parameters)
                save_global_model(weights)
        else:
            print(f"⚠️  Warning: No results to aggregate in round {server_round}")
        
        return aggregated

    def aggregate_evaluate(self, server_round, results, failures):
        """Aggregate evaluation results from clients and report drift"""
        
        # Extract metrics from results
        metrics_list = []
        drift_clients = []
        
        for client_proxy, eval_res in results:
            # Safely access metrics
            metrics = eval_res.metrics if eval_res.metrics else {}
            metrics_list.append(metrics)
            
            # Check for drift
            if metrics.get("drift_detected", 0) > 0:
                drift_clients.append(str(client_proxy.cid))
        
        # Calculate average metrics
        if metrics_list:
            avg_acc = sum(m.get("accuracy", 0) for m in metrics_list) / len(metrics_list)
        else:
            avg_acc = 0
        
        # Call parent class to aggregate evaluation results
        aggregated = super().aggregate_evaluate(server_round, results, failures)
        
        # Display evaluation results
        if aggregated is not None:
            loss_aggregated, metrics_aggregated = aggregated
            
            print(f"\n{'='*60}")
            print(f"🎯 Round {server_round} - Evaluation Results")
            print(f"   Global Loss: {loss_aggregated:.4f}")
            print(f"   Global Accuracy: {avg_acc:.4f} ({avg_acc*100:.2f}%)")
            
            if drift_clients:
                print(f"   ⚠️  Drift detected on clients: {', '.join(drift_clients)}")
            else:
                print(f"   ✅ No drift detected")
            print(f"{'='*60}\n")
        
        # CRITICAL: Must return the aggregated result, not None
        return aggregated

# -----------------------------
# Start Federated Learning Server
# -----------------------------
if __name__ == "__main__":
    print("="*60)
    print("🚀 Federated Learning Server Starting...")
    print(f"   Input Dimension: {INPUT_DIM}")
    print(f"   Server Address: 0.0.0.0:8081")
    print(f"   Number of Rounds: 5")
    print(f"   Min Clients: 3")
    print("="*60)
    
    # Create custom strategy
    strategy = CustomStrategy(
        fraction_fit=1.0,              # Use all available clients for training
        fraction_evaluate=1.0,         # Use all available clients for evaluation
        min_fit_clients=3,             # Wait for 3 clients before training
        min_evaluate_clients=3,        # Wait for 3 clients before evaluation
        min_available_clients=3,       # Server starts when 3 clients connect
    )

    # Start the Flower server
    fl.server.start_server(
        server_address="0.0.0.0:8081",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
    )
    
    print("\n" + "="*60)
    print("✅ Federated Learning Complete!")
    print("   Final model saved as: global_model.h5")
    print("="*60)