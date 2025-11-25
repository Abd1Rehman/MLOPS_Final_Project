# File: visualize_drift.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

def load_drift_history(log_dir="drift_logs"):
    """Load all drift history CSV files"""
    all_data = []
    
    # Find all drift history CSV files
    pattern = os.path.join(log_dir, "**", "*_drift_history.csv")
    csv_files = glob.glob(pattern, recursive=True)
    
    if not csv_files:
        print(f"❌ No drift history files found in {log_dir}")
        print(f"\nSearched for: {pattern}")
        print(f"\nMake sure you've run federated learning first!")
        return None
    
    print(f"✅ Found {len(csv_files)} drift history files:")
    for file in csv_files:
        print(f"   - {file}")
    
    for file in csv_files:
        df = pd.read_csv(file)
        all_data.append(df)
    
    # Combine all data
    combined_df = pd.concat(all_data, ignore_index=True)
    combined_df['timestamp'] = pd.to_datetime(combined_df['timestamp'])
    
    return combined_df

def plot_drift_over_time(df):
    """Plot drift scores over training rounds"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Data Drift Analysis Over Training Rounds', fontsize=16, fontweight='bold')
    
    # Plot 1: Max drift by node over rounds
    ax1 = axes[0, 0]
    for node in df['node'].unique():
        node_data = df[df['node'] == node]
        ax1.plot(node_data['round'], node_data['max_drift'], marker='o', label=node, linewidth=2)
    ax1.axhline(y=0.15, color='r', linestyle='--', label='Threshold (0.15)', linewidth=2)
    ax1.set_xlabel('Training Round', fontsize=12)
    ax1.set_ylabel('Max Drift Score', fontsize=12)
    ax1.set_title('Maximum Drift Score by Node', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Average drift by node over rounds
    ax2 = axes[0, 1]
    for node in df['node'].unique():
        node_data = df[df['node'] == node]
        ax2.plot(node_data['round'], node_data['avg_drift'], marker='s', label=node, linewidth=2)
    ax2.axhline(y=0.15, color='r', linestyle='--', label='Threshold (0.15)', linewidth=2)
    ax2.set_xlabel('Training Round', fontsize=12)
    ax2.set_ylabel('Avg Drift Score', fontsize=12)
    ax2.set_title('Average Drift Score by Node', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Drift detection frequency
    ax3 = axes[1, 0]
    drift_counts = df.groupby('node')['drift_detected'].sum()
    colors = ['red' if x > 0 else 'green' for x in drift_counts.values]
    drift_counts.plot(kind='bar', ax=ax3, color=colors, alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Node', fontsize=12)
    ax3.set_ylabel('Number of Rounds with Drift', fontsize=12)
    ax3.set_title('Drift Detection Frequency by Node', fontsize=14, fontweight='bold')
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Number of drifted features over time
    ax4 = axes[1, 1]
    for node in df['node'].unique():
        node_data = df[df['node'] == node]
        ax4.plot(node_data['round'], node_data['num_drifted_features'], marker='D', label=node, linewidth=2)
    ax4.set_xlabel('Training Round', fontsize=12)
    ax4.set_ylabel('Number of Drifted Features', fontsize=12)
    ax4.set_title('Drifted Features Count Over Time', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('drift_analysis.png', dpi=300, bbox_inches='tight')
    print("\n✅ Drift visualization saved as: drift_analysis.png")
    plt.show()

def print_drift_summary(df):
    """Print summary statistics"""
    print("\n" + "="*60)
    print("📊 DRIFT DETECTION SUMMARY")
    print("="*60)
    
    for node in df['node'].unique():
        node_data = df[df['node'] == node]
        drift_rounds = node_data['drift_detected'].sum()
        total_rounds = len(node_data)
        avg_max_drift = node_data['max_drift'].mean()
        
        print(f"\n🔸 {node}:")
        print(f"   Rounds with drift: {drift_rounds}/{total_rounds} ({drift_rounds/total_rounds*100:.1f}%)")
        print(f"   Average max drift: {avg_max_drift:.4f}")
        print(f"   Peak drift: {node_data['max_drift'].max():.4f} (Round {node_data.loc[node_data['max_drift'].idxmax(), 'round']})")
        
        if drift_rounds > 0:
            print(f"   Status: ⚠️  DRIFT DETECTED")
        else:
            print(f"   Status: ✅ NO DRIFT")
    
    print("\n" + "="*60)

def main():
    print("="*60)
    print("📈 DRIFT VISUALIZATION TOOL")
    print("="*60)
    print("\n📂 Loading drift history...")
    
    df = load_drift_history("drift_logs")
    
    if df is not None and not df.empty:
        print(f"\n✅ Loaded {len(df)} drift records from {df['node'].nunique()} nodes")
        print_drift_summary(df)
        
        print("\n📊 Generating visualizations...")
        plot_drift_over_time(df)
        
        print("\n" + "="*60)
        print("✅ VISUALIZATION COMPLETE!")
        print("   Check drift_analysis.png for detailed charts")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("❌ NO DRIFT DATA AVAILABLE")
        print("="*60)
        print("\nTo generate drift data:")
        print("1. Run: python simulate_drift.py")
        print("2. Start server: python -m src.federated_server_with_drift_response")
        print("3. Start clients: python -m src.federated_client <node_name>")
        print("4. Then run this script again")
        print("="*60)

if __name__ == "__main__":
    main()