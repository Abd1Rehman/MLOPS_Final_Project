# File: simulate_drift.py
"""
Creates drifted versions of your datasets to simulate real-world data drift scenarios.
This simulates what would happen if air quality worsened, weather patterns changed, etc.
"""

import pandas as pd
import numpy as np
import os
import shutil

def apply_drift_to_dataframe(df, drift_config):
    """
    Apply drift to specific columns based on configuration
    
    drift_config: dict like {
        'column_name': {
            'type': 'shift' or 'scale' or 'noise',
            'value': amount of drift
        }
    }
    """
    df_drifted = df.copy()
    
    for col, config in drift_config.items():
        if col not in df.columns:
            continue
            
        drift_type = config['type']
        value = config['value']
        
        if drift_type == 'shift':
            # Shift mean (e.g., temperature increases)
            df_drifted[col] = df_drifted[col] + value
            
        elif drift_type == 'scale':
            # Scale values (e.g., multiply by factor)
            df_drifted[col] = df_drifted[col] * value
            
        elif drift_type == 'noise':
            # Add random noise
            noise = np.random.normal(0, value, size=len(df_drifted))
            df_drifted[col] = df_drifted[col] + noise
    
    return df_drifted

# ================================================================
# DRIFT SCENARIOS - Simulate real-world changes
# ================================================================

# Scenario 1: AIR QUALITY DEGRADATION
# Simulate: New industrial activity increases pollution
air_quality_drift = {
    'CO(GT)': {'type': 'scale', 'value': 1.3},      # 30% increase in CO
    'NOx(GT)': {'type': 'scale', 'value': 1.4},     # 40% increase in NOx
    'NO2(GT)': {'type': 'scale', 'value': 1.35},    # 35% increase in NO2
    'C6H6(GT)': {'type': 'scale', 'value': 1.25},   # 25% increase in benzene
    'PT08.S1(CO)': {'type': 'scale', 'value': 1.3},
    'PT08.S3(NOx)': {'type': 'scale', 'value': 1.35},
    'PT08.S4(NO2)': {'type': 'scale', 'value': 1.3},
}

# Scenario 2: WEATHER PATTERN CHANGE
# Simulate: Climate shift - warmer and drier
weather_drift = {
    'Data.Temperature.Avg Temp': {'type': 'shift', 'value': 5.0},   # +5°C warmer
    'Data.Temperature.Max Temp': {'type': 'shift', 'value': 7.0},   # +7°C max temp
    'Data.Temperature.Min Temp': {'type': 'shift', 'value': 3.0},   # +3°C min temp
    'Data.Precipitation': {'type': 'scale', 'value': 0.6},          # 40% less rain
    'Data.Wind.Speed': {'type': 'scale', 'value': 1.2},             # 20% windier
}

# Scenario 3: LIFESTYLE CHANGE (Wearables)
# Simulate: Post-pandemic - people more sedentary again
wearable_drift = {
    'steps': {'type': 'scale', 'value': 0.7},           # 30% fewer steps
    'calories_burned': {'type': 'scale', 'value': 0.75},# 25% fewer calories
    'active_minutes': {'type': 'scale', 'value': 0.65}, # 35% less activity
    'distance_km': {'type': 'scale', 'value': 0.7},     # 30% less distance
    'heart_rate_avg': {'type': 'scale', 'value': 0.95}, # 5% lower heart rate
}

# ================================================================
# PROCESS DATASETS
# ================================================================

def create_drifted_datasets():
    """Create drifted versions of all datasets"""
    
    # Create output directories
    os.makedirs("data_drifted/node_air_quality", exist_ok=True)
    os.makedirs("data_drifted/node_weather", exist_ok=True)
    os.makedirs("data_drifted/node_wearable", exist_ok=True)
    
    print("="*60)
    print("🔬 SIMULATING DATA DRIFT")
    print("="*60)
    
    drift_created = False
    
    # Process Air Quality
    print("\n📊 Processing Air Quality Data...")
    air_files = []
    if os.path.exists("data/node_air_quality"):
        for file in os.listdir("data/node_air_quality"):
            if file.endswith(('.xlsx', '.csv')):
                air_files.append(file)
    
    if air_files:
        for file in air_files:
            filepath = os.path.join("data/node_air_quality", file)
            try:
                if file.endswith('.xlsx'):
                    df_air = pd.read_excel(filepath)
                else:
                    df_air = pd.read_csv(filepath)
                
                print(f"   Original ({file}): {len(df_air)} samples")
                
                # Apply drift
                df_air_drifted = apply_drift_to_dataframe(df_air, air_quality_drift)
                
                # Save drifted version
                output_path = os.path.join("data_drifted/node_air_quality", file)
                if file.endswith('.xlsx'):
                    df_air_drifted.to_excel(output_path, index=False)
                else:
                    df_air_drifted.to_csv(output_path, index=False)
                
                print(f"   ✅ Drifted version saved to: {output_path}")
                
                # Show example of drift
                for col in ['CO(GT)', 'NOx(GT)']:
                    if col in df_air.columns:
                        orig_mean = df_air[col].mean()
                        drift_mean = df_air_drifted[col].mean()
                        print(f"   Example: {col} mean {orig_mean:.2f} → {drift_mean:.2f}")
                        break
                
                drift_created = True
            except Exception as e:
                print(f"   ❌ Error processing {file}: {e}")
    else:
        print("   ❌ No air quality files found in data/node_air_quality/")
    
    # Process Weather
    print("\n🌤️  Processing Weather Data...")
    weather_files = []
    if os.path.exists("data/node_weather"):
        for file in os.listdir("data/node_weather"):
            if file.endswith(('.xlsx', '.csv')):
                weather_files.append(file)
    
    if weather_files:
        for file in weather_files:
            filepath = os.path.join("data/node_weather", file)
            try:
                if file.endswith('.xlsx'):
                    df_weather = pd.read_excel(filepath)
                else:
                    df_weather = pd.read_csv(filepath)
                
                print(f"   Original ({file}): {len(df_weather)} samples")
                
                # Apply drift
                df_weather_drifted = apply_drift_to_dataframe(df_weather, weather_drift)
                
                # Save drifted version
                output_path = os.path.join("data_drifted/node_weather", file)
                if file.endswith('.xlsx'):
                    df_weather_drifted.to_excel(output_path, index=False)
                else:
                    df_weather_drifted.to_csv(output_path, index=False)
                
                print(f"   ✅ Drifted version saved to: {output_path}")
                
                # Show example of drift
                if 'Data.Temperature.Avg Temp' in df_weather.columns:
                    orig_mean = df_weather['Data.Temperature.Avg Temp'].mean()
                    drift_mean = df_weather_drifted['Data.Temperature.Avg Temp'].mean()
                    print(f"   Example: Avg Temp {orig_mean:.2f}°C → {drift_mean:.2f}°C")
                
                drift_created = True
            except Exception as e:
                print(f"   ❌ Error processing {file}: {e}")
    else:
        print("   ❌ No weather files found in data/node_weather/")
    
    # Process Wearable
    print("\n⌚ Processing Wearable Data...")
    wearable_files = []
    if os.path.exists("data/node_wearable"):
        for file in os.listdir("data/node_wearable"):
            if file.endswith(('.xlsx', '.csv')):
                wearable_files.append(file)
    
    if wearable_files:
        for file in wearable_files:
            filepath = os.path.join("data/node_wearable", file)
            try:
                if file.endswith('.xlsx'):
                    df_wearable = pd.read_excel(filepath)
                else:
                    df_wearable = pd.read_csv(filepath)
                
                print(f"   Original ({file}): {len(df_wearable)} samples")
                
                # Apply drift
                df_wearable_drifted = apply_drift_to_dataframe(df_wearable, wearable_drift)
                
                # Save drifted version
                output_path = os.path.join("data_drifted/node_wearable", file)
                if file.endswith('.xlsx'):
                    df_wearable_drifted.to_excel(output_path, index=False)
                else:
                    df_wearable_drifted.to_csv(output_path, index=False)
                
                print(f"   ✅ Drifted version saved to: {output_path}")
                
                # Show example of drift
                if 'steps' in df_wearable.columns:
                    orig_mean = df_wearable['steps'].mean()
                    drift_mean = df_wearable_drifted['steps'].mean()
                    print(f"   Example: Steps {orig_mean:.0f} → {drift_mean:.0f}")
                
                drift_created = True
            except Exception as e:
                print(f"   ❌ Error processing {file}: {e}")
    else:
        print("   ❌ No wearable files found in data/node_wearable/")
    
    print("\n" + "="*60)
    if drift_created:
        print("✅ DRIFT SIMULATION COMPLETE!")
        print("="*60)
        print("\nDrifted datasets created in: data_drifted/")
    else:
        print("❌ DRIFT SIMULATION FAILED!")
        print("="*60)
        print("\nNo data files were found or processed.")
        print("Please ensure you have data in:")
        print("   - data/node_air_quality/")
        print("   - data/node_weather/")
        print("   - data/node_wearable/")
    print("="*60)

if __name__ == "__main__":
    create_drifted_datasets()