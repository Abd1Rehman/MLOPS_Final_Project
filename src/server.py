# File: src/federated_server_with_drift_response.py

import flwr as fl
from flwr.common import parameters_to_ndarrays
from src.model import build_model
from src.config import INPUT_DIM
import json
import os
from datetime import datetime

# -----------------------------
# Build global model
# -----------------------------
global_model = build_model(input_dim=INPUT_DIM)

# -----------------------------
# Drift tracking
# -----------------------------
drift_alerts = []
DRIFT_THRESHOLD_PERCENTAGE = 0.5  # If 50% of clients detect drift, trigger response

# -----------------------------
# Save global model with version
# -----------------------------
def save_global_model(weights, round_num=0, drift_detected=False):
    """Save the aggregated global model to disk with versioning"""
    global_model.set_weights(weights)
    
    # Save current model
    path = "global_model.h5"
    global_model.save(path)
    print(f"✅ Saved global model to {path}")
    
    # Save versioned model if drift detected
    if drift_detected:
        os.makedirs("models/versions", exist_ok=True)
        drift_path = f"models/versions/model_round{round_num}_drift_detected.h5"
        global_model.save(drift_path)
        print(f"⚠️  Drift-triggered model saved to {drift_path}")

# -----------------------------
# Log drift alert
# -----------------------------
def log_drift_alert(round_num, drifted_clients, total_clients, avg_drift):
    """Log when significant drift is detected"""
    alert = {
        "timestamp": datetime.now().isoformat(),
        "round": round_num,
        "drifted_clients": drifted_clients,
        "total_clients": total_clients,
        "drift_percentage": len(drifted_clients) / total_clients,
        "avg_drift_score": avg_drift,
        "action": "continue" if len(drifted_clients) / total_clients < DRIFT_THRESHOLD_PERCENTAGE else "alert"
    }
    
    drift_alerts.append(alert)
    
    # Save alerts to file
    os.makedirs("drift_logs", exist_ok=True)
    with open("drift_logs/server_drift_alerts.json", "w") as f:
        json.dump(drift_alerts, f, indent=2)
    
    return alert

# -----------------------------
# Custom FedAvg strategy with drift response
# -----------------------------
class DriftAwareStrategy(fl.server.strategy.FedAvg):
    """Federated Averaging strategy with automated drift response"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.round_drift_history = []
    
    def aggregate_fit(self, server_round, results, failures):
        """Aggregate model weights from clients"""
        
        # Extract metrics from results
        metrics_list = []
        drift_clients = []
        
        for client_proxy, fit_res in results:
            metrics = fit_res.metrics if fit_res.metrics else {}
            metrics_list.append(metrics)
            
            # Check for drift (during training phase, this should be 0)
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
        print(f"   Clients participated: {len(results)}")
        print(f"{'='*60}\n")
        
        # Call parent class to perform FedAvg aggregation
        aggregated = super().aggregate_fit(server_round, results, failures)
        
        # Save global model after aggregation
        if aggregated is not None:
            parameters, _ = aggregated
            if parameters is not None:
                weights = parameters_to_ndarrays(parameters)
                save_global_model(weights, server_round, drift_detected=False)
        else:
            print(f"⚠️  Warning: No results to aggregate in round {server_round}")
        
        return aggregated

    def aggregate_evaluate(self, server_round, results, failures):
        """Aggregate evaluation results and respond to drift"""
        
        # Extract metrics from results
        metrics_list = []
        drift_clients = []
        drift_scores = []
        
        for client_proxy, eval_res in results:
            metrics = eval_res.metrics if eval_res.metrics else {}
            metrics_list.append(metrics)
            
            # Check for drift (this is where drift is actually detected)
            if metrics.get("drift_detected", 0) > 0:
                drift_clients.append(str(client_proxy.cid))
                drift_scores.append(metrics.get("max_drift", 0))
        
        # Calculate average metrics
        if metrics_list:
            avg_acc = sum(m.get("accuracy", 0) for m in metrics_list) / len(metrics_list)
            avg_drift = sum(m.get("avg_drift", 0) for m in metrics_list) / len(metrics_list)
        else:
            avg_acc = 0
            avg_drift = 0
        
        # Call parent class to aggregate evaluation results
        aggregated = super().aggregate_evaluate(server_round, results, failures)
        
        # Display evaluation results
        if aggregated is not None:
            loss_aggregated, metrics_aggregated = aggregated
            
            print(f"\n{'='*60}")
            print(f"🎯 Round {server_round} - Evaluation Results")
            print(f"   Global Loss: {loss_aggregated:.4f}")
            print(f"   Global Accuracy: {avg_acc:.4f} ({avg_acc*100:.2f}%)")
            print(f"   Average Drift Score: {avg_drift:.4f}")
            
            if drift_clients:
                drift_percentage = len(drift_clients) / len(results)
                print(f"\n   ⚠️  DRIFT DETECTED!")
                print(f"   Affected Clients: {', '.join(drift_clients)}")
                print(f"   Drift Percentage: {drift_percentage*100:.1f}% ({len(drift_clients)}/{len(results)})")
                
                # Log drift alert
                alert = log_drift_alert(
                    round_num=server_round,
                    drifted_clients=drift_clients,
                    total_clients=len(results),
                    avg_drift=avg_drift
                )
                
                # DRIFT RESPONSE DECISION
                if drift_percentage >= DRIFT_THRESHOLD_PERCENTAGE:
                    print(f"\n   🚨 CRITICAL DRIFT THRESHOLD EXCEEDED!")
                    print(f"   Recommended Actions:")
                    print(f"      1. Investigate data quality on affected clients")
                    print(f"      2. Consider retraining with updated data")
                    print(f"      3. Adjust drift threshold or preprocessing")
                    print(f"      4. Review model performance degradation")
                    
                    # Save current global model as drift-triggered version
                    # Note: aggregated from evaluate contains (loss, metrics), not parameters
                    # So we save the current global_model which has the latest weights
                    os.makedirs("models/versions", exist_ok=True)
                    drift_path = f"models/versions/model_round{server_round}_drift_detected.h5"
                    global_model.save(drift_path)
                    print(f"\n   📦 Drift-triggered model saved to {drift_path}")
                else:
                    print(f"\n   ℹ️  Drift within acceptable limits")
                    print(f"   Continuing training...")
            else:
                print(f"   ✅ No drift detected")
            
            print(f"{'='*60}\n")
        
        return aggregated

# -----------------------------
# Start Federated Learning Server
# -----------------------------
if __name__ == "__main__":
    print("="*60)
    print("🚀 Federated Learning Server with Drift Response")
    print(f"   Input Dimension: {INPUT_DIM}")
    print(f"   Server Address: 0.0.0.0:8081")
    print(f"   Number of Rounds: 5")
    print(f"   Drift Alert Threshold: {DRIFT_THRESHOLD_PERCENTAGE*100}%")
    print("="*60)
    
    # Create drift-aware strategy
    strategy = DriftAwareStrategy(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
    )

    # Start the Flower server
    fl.server.start_server(
        server_address="0.0.0.0:8081",
        config=fl.server.ServerConfig(num_rounds=5),
        strategy=strategy,
    )
    
    print("\n" + "="*60)
    print("✅ Federated Learning Complete!")
    print(f"   Final model: global_model.h5")
    print(f"   Drift alerts: drift_logs/server_drift_alerts.json")
    print(f"   Model versions: models/versions/")
    print("="*60)
    
    # Summary of drift alerts
    if drift_alerts:
        print("\n📊 Drift Alert Summary:")
        for alert in drift_alerts:
            action_emoji = "🚨" if alert["action"] == "alert" else "ℹ️"
            print(f"   {action_emoji} Round {alert['round']}: "
                  f"{len(alert['drifted_clients'])} clients affected "
                  f"({alert['drift_percentage']*100:.1f}%)")
    else:
        print("\n✅ No drift alerts during training")