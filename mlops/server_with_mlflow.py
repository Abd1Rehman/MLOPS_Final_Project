# File: mlops/server_with_mlflow.py

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import flwr as fl
from flwr.common import parameters_to_ndarrays
from src.model import build_model
from src.config import INPUT_DIM
import mlflow
import mlflow.keras
from datetime import datetime
import json

# ----------------------------- 
# MLflow Configuration
# ----------------------------- 
mlflow.set_experiment("federated_health_monitoring")
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))

# ----------------------------- 
# Build global model
# ----------------------------- 
global_model = build_model(input_dim=INPUT_DIM)

# ----------------------------- 
# Configuration
# ----------------------------- 
DRIFT_THRESHOLD_PERCENTAGE = 0.5
drift_alerts = []

# ----------------------------- 
# Helper Functions
# ----------------------------- 
def save_global_model(weights, round_num=0):
    """Save the aggregated global model"""
    global_model.set_weights(weights)
    path = "global_model.h5"
    global_model.save(path)
    print(f"✅ Saved global model to {path}")

def log_drift_alert(round_num, drifted_clients, total_clients, avg_drift):
    """Log drift alert"""
    alert = {
        "timestamp": datetime.now().isoformat(),
        "round": round_num,
        "drifted_clients": drifted_clients,
        "total_clients": total_clients,
        "drift_percentage": len(drifted_clients) / total_clients,
        "avg_drift_score": avg_drift,
    }
    drift_alerts.append(alert)
    
    os.makedirs("drift_logs", exist_ok=True)
    with open("drift_logs/server_drift_alerts.json", "w") as f:
        json.dump(drift_alerts, f, indent=2)
    
    return alert

# ----------------------------- 
# MLflow Strategy
# ----------------------------- 
class MLflowStrategy(fl.server.strategy.FedAvg):
    """Federated Averaging with MLflow tracking"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mlflow_run = None
    
    def initialize_parameters(self, client_manager):
        """Start MLflow run and log parameters"""
        self.mlflow_run = mlflow.start_run(
            run_name=f"FL_Training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        
        # Log hyperparameters
        mlflow.log_param("num_rounds", 5)
        mlflow.log_param("num_clients", 3)
        mlflow.log_param("input_dim", INPUT_DIM)
        mlflow.log_param("drift_threshold", DRIFT_THRESHOLD_PERCENTAGE)
        mlflow.log_param("model_type", "Dense Neural Network")
        mlflow.log_param("optimizer", "adam")
        
        print("✅ MLflow run started")
        print(f"   Experiment: federated_health_monitoring")
        print(f"   Run ID: {self.mlflow_run.info.run_id}")
        
        return super().initialize_parameters(client_manager)
    
    def aggregate_fit(self, server_round, results, failures):
        """Aggregate training results and log to MLflow"""
        
        # Extract metrics
        metrics_list = []
        for client_proxy, fit_res in results:
            metrics = fit_res.metrics if fit_res.metrics else {}
            metrics_list.append(metrics)
        
        # Calculate averages
        if metrics_list:
            avg_loss = sum(m.get("train_loss", 0) for m in metrics_list) / len(metrics_list)
            avg_acc = sum(m.get("train_accuracy", 0) for m in metrics_list) / len(metrics_list)
        else:
            avg_loss = 0
            avg_acc = 0
        
        # Log to MLflow
        mlflow.log_metric("train_loss", avg_loss, step=server_round)
        mlflow.log_metric("train_accuracy", avg_acc, step=server_round)
        mlflow.log_metric("num_participating_clients", len(results), step=server_round)
        mlflow.log_metric("num_failures", len(failures), step=server_round)
        
        # Display
        print(f"\n{'='*60}")
        print(f"📊 Round {server_round} - Training Aggregation")
        print(f"   Average Loss: {avg_loss:.4f}")
        print(f"   Average Accuracy: {avg_acc:.4f} ({avg_acc*100:.2f}%)")
        print(f"   Clients: {len(results)}")
        print(f"   📈 Metrics logged to MLflow")
        print(f"{'='*60}\n")
        
        # Aggregate weights
        aggregated = super().aggregate_fit(server_round, results, failures)
        
        # Save model
        if aggregated is not None:
            parameters, _ = aggregated
            if parameters is not None:
                weights = parameters_to_ndarrays(parameters)
                save_global_model(weights, server_round)
                
                # Log model to MLflow
                try:
                    mlflow.keras.log_model(global_model, f"model_round_{server_round}")
                    print(f"   ✅ Model logged to MLflow")
                except Exception as e:
                    print(f"   ⚠️  Could not log model to MLflow: {e}")
        
        return aggregated
    
    def aggregate_evaluate(self, server_round, results, failures):
        """Aggregate evaluation results and log to MLflow"""
        
        # Extract metrics
        metrics_list = []
        drift_clients = []
        
        for client_proxy, eval_res in results:
            metrics = eval_res.metrics if eval_res.metrics else {}
            metrics_list.append(metrics)
            
            if metrics.get("drift_detected", 0) > 0:
                drift_clients.append(str(client_proxy.cid))
        
        # Calculate averages
        if metrics_list:
            avg_acc = sum(m.get("accuracy", 0) for m in metrics_list) / len(metrics_list)
            avg_drift = sum(m.get("avg_drift", 0) for m in metrics_list) / len(metrics_list)
            max_drift = max([m.get("max_drift", 0) for m in metrics_list])
        else:
            avg_acc = avg_drift = max_drift = 0
        
        # Aggregate
        aggregated = super().aggregate_evaluate(server_round, results, failures)
        
        if aggregated is not None:
            loss_aggregated, _ = aggregated
            
            # Log to MLflow
            mlflow.log_metric("eval_loss", loss_aggregated, step=server_round)
            mlflow.log_metric("eval_accuracy", avg_acc, step=server_round)
            mlflow.log_metric("avg_drift_score", avg_drift, step=server_round)
            mlflow.log_metric("max_drift_score", max_drift, step=server_round)
            mlflow.log_metric("num_drifted_clients", len(drift_clients), step=server_round)
            
            # Display
            print(f"\n{'='*60}")
            print(f"🎯 Round {server_round} - Evaluation Results")
            print(f"   Global Loss: {loss_aggregated:.4f}")
            print(f"   Global Accuracy: {avg_acc:.4f} ({avg_acc*100:.2f}%)")
            print(f"   Avg Drift Score: {avg_drift:.4f}")
            print(f"   Max Drift Score: {max_drift:.4f}")
            
            if drift_clients:
                drift_pct = len(drift_clients) / len(results)
                print(f"\n   ⚠️  DRIFT DETECTED!")
                print(f"   Affected Clients: {len(drift_clients)}/{len(results)}")
                print(f"   Drift Percentage: {drift_pct*100:.1f}%")
                
                # Log alert
                alert = log_drift_alert(server_round, drift_clients, len(results), avg_drift)
                
                # Tag in MLflow
                if drift_pct >= DRIFT_THRESHOLD_PERCENTAGE:
                    mlflow.set_tag("critical_drift", "true")
                    mlflow.set_tag("critical_drift_round", server_round)
                    print(f"   🚨 CRITICAL DRIFT THRESHOLD EXCEEDED!")
                    
                    # Save drift-triggered model
                    os.makedirs("models/versions", exist_ok=True)
                    drift_path = f"models/versions/model_round{server_round}_drift_detected.h5"
                    global_model.save(drift_path)
                    print(f"   📦 Drift model saved: {drift_path}")
            else:
                print(f"   ✅ No drift detected")
            
            print(f"   📈 Metrics logged to MLflow")
            print(f"{'='*60}\n")
        
        return aggregated

# ----------------------------- 
# Main Server
# ----------------------------- 
if __name__ == "__main__":
    print("="*60)
    print("🚀 Federated Learning Server with MLflow Tracking")
    print(f"   Input Dimension: {INPUT_DIM}")
    print(f"   Server Address: 0.0.0.0:8081")
    print(f"   Number of Rounds: 5")
    print(f"   MLflow Tracking: ./mlruns")
    print("="*60)
    print()
    print("💡 TIP: Start MLflow UI in another terminal:")
    print("   mlflow ui")
    print("   Then visit: http://localhost:5000")
    print()
    print("="*60)
    
    # Create strategy
    strategy = MLflowStrategy(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
    )
    
    try:
        # Start server
        fl.server.start_server(
            server_address="0.0.0.0:8081",
            config=fl.server.ServerConfig(num_rounds=5),
            strategy=strategy,
        )
    except KeyboardInterrupt:
        print("\n\n⚠️  Server stopped by user")
    except Exception as e:
        print(f"\n\n❌ Server error: {e}")
        raise
    finally:
        # End MLflow run
        if strategy.mlflow_run:
            mlflow.end_run()
            print("\n✅ MLflow run completed")
            print(f"   Run ID: {strategy.mlflow_run.info.run_id}")
            print(f"   View in UI: mlflow ui")
    
    print("\n" + "="*60)
    print("✅ Federated Learning Complete!")
    print(f"   Final model: global_model.h5")
    print(f"   MLflow data: mlruns/")
    print(f"   Drift alerts: drift_logs/server_drift_alerts.json")
    print("="*60)