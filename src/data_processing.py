# File: src/data_processing.py

import pandas as pd
import numpy as np

# Helper function to load file (CSV or Excel)
def load_file(file_path):
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
        df = pd.read_excel(file_path)
    else:
        raise ValueError("Unsupported file type. Must be CSV or Excel.")
    return df

# Air Quality (Excel)
def load_air_quality(file_path):
    df = load_file(file_path)
    df = df[['CO(GT)','PT08.S1(CO)','NMHC(GT)','C6H6(GT)','PT08.S2(NMHC)',
             'NOx(GT)','PT08.S3(NOx)','NO2(GT)','PT08.S4(NO2)','PT08.S5(O3)','T','RH','AH']]
    df = df.fillna(df.mean())
    return df

# Weather (CSV)
def load_weather(file_path):
    df = load_file(file_path)
    df = df[['Data.Temperature.Avg Temp','Data.Temperature.Max Temp',
             'Data.Temperature.Min Temp','Data.Wind.Speed','Data.Precipitation']]
    df = df.fillna(df.mean())
    return df

# Wearable (CSV)
def load_wearable(file_path):
    df = load_file(file_path)
    df = df[['steps','calories_burned','distance_km','active_minutes','sleep_hours','heart_rate_avg']]
    df = df.fillna(df.mean())
    return df

def preprocess_node(df, node_type, normalize=False, baseline_stats=None):
    """
    Preprocess node data WITHOUT normalization by default.
    
    Parameters:
    - df: Input dataframe
    - node_type: Type of node (air_quality, weather, wearable)
    - normalize: Whether to normalize (set to False to preserve drift)
    - baseline_stats: If provided, use these stats for normalization
    
    Returns:
    - Preprocessed dataframe
    """
    # ----------------------
    # Handle missing values
    # ----------------------
    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            df[col] = df[col].fillna(df[col].mean())
        else:
            df[col] = df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 0)

    # ----------------------
    # Clip extreme outliers
    # ----------------------
    numeric_cols = df.select_dtypes(include='number').columns
    for col in numeric_cols:
        mean = df[col].mean()
        std = df[col].std()
        df[col] = np.clip(df[col], mean - 3*std, mean + 3*std)

    # ----------------------
    # Feature engineering
    # ----------------------
    if node_type == "air_quality":
        if 'NOx(GT)' in df.columns and 'NO2(GT)' in df.columns:
            df['NOx_NO2_ratio'] = df['NOx(GT)'] / (df['NO2(GT)'] + 1e-6)
        if 'CO(GT)' in df.columns and 'NMHC(GT)' in df.columns:
            df['CO_NMHC_ratio'] = df['CO(GT)'] / (df['NMHC(GT)'] + 1e-6)

    elif node_type == "weather":
        if 'Data.Temperature.Min Temp' in df.columns and 'Data.Temperature.Max Temp' in df.columns:
            df['Temp_avg'] = (df['Data.Temperature.Min Temp'] + df['Data.Temperature.Max Temp']) / 2

    elif node_type == "wearable":
        if 'active_minutes' in df.columns and 'steps' in df.columns:
            df['activity_ratio'] = df['active_minutes'] / (df['steps'] + 1e-6)

    # ----------------------
    # CRITICAL: Only normalize if explicitly requested
    # For drift detection, DO NOT normalize!
    # ----------------------
    if normalize:
        numeric_cols = df.select_dtypes(include='number').columns
        
        if baseline_stats is not None:
            # Normalize using baseline statistics (for drifted data)
            for col in numeric_cols:
                if col in baseline_stats:
                    df[col] = (df[col] - baseline_stats[col]['mean']) / (baseline_stats[col]['std'] + 1e-6)
        else:
            # Normalize using own statistics (for baseline data)
            df[numeric_cols] = (df[numeric_cols] - df[numeric_cols].mean()) / (df[numeric_cols].std() + 1e-6)

    return df