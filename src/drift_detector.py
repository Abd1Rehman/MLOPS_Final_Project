# File: src/drift_detector.py

import numpy as np
import pandas as pd
import json
import os
from datetime import datetime

class DriftDetector:
    """
    Enhanced drift detector using mean shift detection.
    Tracks drift over time and saves detailed reports.
    """

    def __init__(self, baseline_stats, threshold=0.15, log_dir="drift_logs"):
        """
        baseline_stats: dict → {"feature_name": {"mean": ..., "std": ...}}
        threshold: float → drift tolerance (0.15 = 15% deviation)
        log_dir: str → directory to save drift reports
        """ 
        self.baseline_stats = baseline_stats
        self.threshold = threshold
        self.log_dir = log_dir
        self.drift_history = []
        
        # Create log directory if it doesn't exist
        os.makedirs(self.log_dir, exist_ok=True)

    def calculate_feature_drift(self, baseline_mean, incoming_mean):
        """Return absolute percentage shift between baseline and new mean."""
        return abs(incoming_mean - baseline_mean) / (abs(baseline_mean) + 1e-8)

    def detect(self, df, node_name="unknown", round_num=0):
        """
        df: incoming pandas dataframe
        node_name: name of the client node
        round_num: current training round
        
        Returns:
            drift_detected (bool),
            drift_report (dict)
        """
        drift_report = {
            "timestamp": datetime.now().isoformat(),
            "node": str(node_name),
            "round": int(round_num),
            "features": {},
            "drifted_features": [],
            "max_drift": 0.0,
            "avg_drift": 0.0
        }
        
        drift_detected = False
        drift_values = []

        for feature in df.columns:
            if feature not in self.baseline_stats:
                continue
                
            incoming_mean = df[feature].mean()
            incoming_std = df[feature].std()
            baseline_mean = self.baseline_stats[feature]["mean"]
            baseline_std = self.baseline_stats[feature]["std"]

            # Compute drift (percentage deviation)
            drift = self.calculate_feature_drift(baseline_mean, incoming_mean)
            drift_values.append(drift)

            # Check if numpy types need conversion
            is_drifted = bool(drift > self.threshold)
            
            # Store detailed feature info (ensure all values are JSON serializable)
            drift_report["features"][str(feature)] = {
                "baseline_mean": float(baseline_mean),
                "current_mean": float(incoming_mean),
                "baseline_std": float(baseline_std),
                "current_std": float(incoming_std),
                "drift_score": float(drift),
                "drifted": is_drifted
            }

            # Track drifted features
            if is_drifted:
                drift_detected = True
                drift_report["drifted_features"].append({
                    "feature": str(feature),
                    "drift_score": float(drift),
                    "baseline_mean": float(baseline_mean),
                    "current_mean": float(incoming_mean)
                })

        # Summary statistics (ensure all values are JSON serializable)
        if drift_values:
            drift_report["max_drift"] = float(max(drift_values))
            drift_report["avg_drift"] = float(np.mean(drift_values))
        
        drift_report["drift_detected"] = bool(drift_detected)
        
        # Save to history
        self.drift_history.append(drift_report)
        
        # Save detailed report to file
        self._save_drift_report(drift_report)
        
        # Print summary
        self._print_drift_summary(drift_report)

        return drift_detected, drift_report

    def _save_drift_report(self, drift_report):
        """Save drift report as JSON file"""
        try:
            timestamp = drift_report["timestamp"].replace(":", "-").replace(".", "-")
            filename = f"{drift_report['node']}_round{drift_report['round']}_{timestamp}.json"
            filepath = os.path.join(self.log_dir, filename)
            
            with open(filepath, 'w') as f:
                json.dump(drift_report, f, indent=2)
            
            print(f"   💾 Drift report saved: {filepath}")
        except Exception as e:
            print(f"   ⚠️  Warning: Could not save drift report: {e}")

    def _print_drift_summary(self, drift_report):
        """Print a formatted summary of drift detection"""
        print(f"\n{'='*60}")
        print(f"📈 Drift Detection Summary")
        print(f"   Node: {drift_report['node']}")
        print(f"   Round: {drift_report['round']}")
        print(f"   Max Drift: {drift_report['max_drift']:.4f}")
        print(f"   Avg Drift: {drift_report['avg_drift']:.4f}")
        print(f"   Threshold: {self.threshold:.4f}")
        
        if drift_report['drift_detected']:
            print(f"   ⚠️  STATUS: DRIFT DETECTED")
            print(f"\n   Drifted Features ({len(drift_report['drifted_features'])}):")
            for item in drift_report['drifted_features'][:5]:  # Show top 5
                print(f"      • {item['feature']}: {item['drift_score']:.4f} "
                      f"(baseline: {item['baseline_mean']:.2f} → current: {item['current_mean']:.2f})")
        else:
            print(f"   ✅ STATUS: NO DRIFT")
        
        print(f"{'='*60}\n")

    def save_drift_history(self, filename="drift_history.csv"):
        """Save complete drift history as CSV for analysis"""
        if not self.drift_history:
            print("No drift history to save.")
            return
        
        try:
            # Flatten history for CSV
            rows = []
            for report in self.drift_history:
                row = {
                    "timestamp": report["timestamp"],
                    "node": report["node"],
                    "round": report["round"],
                    "drift_detected": report["drift_detected"],
                    "max_drift": report["max_drift"],
                    "avg_drift": report["avg_drift"],
                    "num_drifted_features": len(report["drifted_features"])
                }
                rows.append(row)
            
            df = pd.DataFrame(rows)
            filepath = os.path.join(self.log_dir, filename)
            df.to_csv(filepath, index=False)
            print(f"✅ Drift history saved to: {filepath}")
        except Exception as e:
            print(f"⚠️  Warning: Could not save drift history: {e}")


def compute_baseline_stats(df):
    """
    Computes baseline feature statistics from original training data.
    Only numeric columns are considered for drift detection.
    Returns dict: {feature: {"mean": ..., "std": ...}}
    """
    stats = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        stats[col] = {
            "mean": float(df[col].mean()),
            "std": float(df[col].std() + 1e-8)
        }

    return stats