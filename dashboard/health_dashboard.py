"""
Federated Health Monitoring Dashboard
Real-time health risk assessment using trained FL model
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Try to import model utilities
try:
    from tensorflow.keras.models import load_model
    import mlflow
    MODEL_AVAILABLE = True
except ImportError:
    MODEL_AVAILABLE = False
    st.warning("⚠️ TensorFlow/MLflow not available. Running in demo mode.")

# ==============================================================================
# PAGE CONFIG
# ==============================================================================
st.set_page_config(
    page_title="Health Risk Monitor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# CUSTOM CSS
# ==============================================================================
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .risk-high {
        background-color: #ff4b4b;
        color: white;
        padding: 1rem;
        border-radius: 10px;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
    }
    .risk-low {
        background-color: #00cc00;
        color: white;
        padding: 1rem;
        border-radius: 10px;
        font-size: 1.5rem;
        font-weight: bold;
        text-align: center;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 1.2rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# LOAD MODEL
# ==============================================================================
@st.cache_resource
def load_fl_model():
    """Load the trained federated learning model"""
    # Try multiple possible locations
    possible_paths = [
        "global_model.h5",           # Same directory
        "../global_model.h5",        # Parent directory
        "/app/global_model.h5",      # Docker absolute path
        "models/global_model.h5",    # Models folder
        "../models/global_model.h5"  # Parent models folder
    ]
    
    for model_path in possible_paths:
        if os.path.exists(model_path):
            try:
                model = load_model(model_path)
                st.sidebar.success(f"✅ Model loaded from: {model_path}")
                return model, None
            except Exception as e:
                continue
    
    # Show debug info
    current_dir = os.getcwd()
    files_here = os.listdir(current_dir)
    
    error_msg = f"""
    Model file not found in any location.
    
    Current directory: {current_dir}
    Files in current dir: {files_here[:10]}
    
    Please ensure federated learning training has completed.
    """
    
    return None, error_msg

# ==============================================================================
# LOAD DRIFT LOGS
# ==============================================================================
# Replace the load_drift_data function:
@st.cache_data(ttl=60)
def load_drift_data():
    """Load drift detection logs"""
    possible_drift_dirs = [
        "drift_logs",
        "../drift_logs",
        "/app/drift_logs"
    ]
    
    drift_dir = None
    for d in possible_drift_dirs:
        if os.path.exists(d):
            drift_dir = d
            break
    
    if drift_dir is None:
        return pd.DataFrame(), []
    
    # Load server drift alerts
    server_alerts = []
    server_file = os.path.join(drift_dir, "server_drift_alerts.json")
    if os.path.exists(server_file):
        try:
            with open(server_file, 'r') as f:
                server_alerts = json.load(f)
        except Exception as e:
            pass
    
    # Load individual client drift reports
    client_reports = []
    for root, dirs, files in os.walk(drift_dir):
        for file in files:
            if file.endswith('.json') and 'round' in file:
                try:
                    with open(os.path.join(root, file), 'r') as f:
                        client_reports.append(json.load(f))
                except:
                    pass
    
    return pd.DataFrame(server_alerts), client_reports


# Replace the load_mlflow_metrics function:
@st.cache_data(ttl=60)
def load_mlflow_metrics():
    """Load MLflow experiment metrics"""
    possible_mlflow_uris = [
        "file:./mlruns",
        "file:../mlruns",
        "file:/app/mlruns"
    ]
    
    for mlflow_uri in possible_mlflow_uris:
        try:
            mlflow.set_tracking_uri(mlflow_uri)
            experiment = mlflow.get_experiment_by_name("federated_health_monitoring")
            
            if experiment is not None:
                runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
                if not runs.empty:
                    return runs
        except Exception as e:
            continue
    
    return pd.DataFrame()

# ==============================================================================
# FEATURE DEFINITIONS (from config.py)
# ==============================================================================
ALL_FEATURES = [
    'CO(GT)', 'PT08.S1(CO)', 'NMHC(GT)', 'C6H6(GT)', 'PT08.S2(NMHC)',
    'NOx(GT)', 'PT08.S3(NOx)', 'NO2(GT)', 'PT08.S4(NO2)', 'PT08.S5(O3)',
    'T', 'RH', 'AH',
    'Data.Temperature.Avg Temp', 'Data.Temperature.Max Temp', 'Data.Temperature.Min Temp',
    'Data.Wind.Speed', 'Data.Precipitation',
    'steps', 'calories_burned', 'distance_km', 'active_minutes', 'sleep_hours', 'heart_rate_avg'
]

# ==============================================================================
# SIDEBAR
# ==============================================================================
st.sidebar.image("https://via.placeholder.com/300x100/1f77b4/ffffff?text=Health+Monitor", use_container_width=True)
st.sidebar.title("🏥 Navigation")
page = st.sidebar.radio("Select View", [
    "🏠 Home",
    "👤 Personal Health Check",
    "🗺️ Public Health Dashboard",
    "📊 Model Performance",
    "⚠️ Drift Monitoring"
])

st.sidebar.markdown("---")
st.sidebar.info("""
**System Status:**
- 🟢 FL Server: Active
- 🟢 MLflow: Running
- 🟢 Drift Detection: Enabled
""")

# ==============================================================================
# PAGE: HOME
# ==============================================================================
if page == "🏠 Home":
    st.markdown('<div class="main-header">🏥 Federated Health Monitoring System</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ### Welcome to the AI-Powered Health Risk Assessment Platform
    
    This system uses **Federated Learning** to predict health risks while keeping your data private and secure.
    
    #### 🎯 Key Features:
    - **Real-time Risk Assessment** - Get instant health risk predictions
    - **Privacy-Preserving** - Your data never leaves your device
    - **Multi-Modal Analysis** - Combines air quality, weather, and wearable data
    - **Drift Detection** - Automatically detects changes in data patterns
    """)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Training Rounds", "5", "Completed")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Active Nodes", "3", "Connected")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Model Accuracy", "~85%", "+2.3%")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.subheader("📈 Quick Stats")
    
    # Load MLflow data
    mlflow_data = load_mlflow_metrics()
    
    if not mlflow_data.empty:
        latest_run = mlflow_data.iloc[0]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"""
            **Latest Training Run:**
            - Run ID: `{latest_run.get('run_id', 'N/A')[:8]}...`
            - Status: {latest_run.get('status', 'N/A')}
            - Duration: {latest_run.get('end_time', 0) - latest_run.get('start_time', 0):.0f}s
            """)
        
        with col2:
            st.success(f"""
            **Model Performance:**
            - Training Accuracy: {latest_run.get('metrics.train_accuracy', 0):.2%}
            - Evaluation Accuracy: {latest_run.get('metrics.eval_accuracy', 0):.2%}
            """)

# ==============================================================================
# PAGE: PERSONAL HEALTH CHECK
# ==============================================================================
elif page == "👤 Personal Health Check":
    st.title("👤 Personal Health Risk Assessment")
    st.markdown("Enter your current health and environment data to get an AI-powered risk assessment.")
    
    # Load model
    model, error = load_fl_model() if MODEL_AVAILABLE else (None, "Model not available")
    
    if model is None:
        st.error(f"❌ {error}")
        st.info("💡 Run `docker-compose up` to train the model first.")
    
    st.markdown("---")
    
    # Create tabs for different data sources
    tab1, tab2, tab3 = st.tabs(["🌫️ Air Quality", "🌤️ Weather", "⌚ Wearable Data"])
    
    # Initialize input dictionary
    user_input = {}
    
    with tab1:
        st.subheader("Air Quality Data")
        st.markdown("*Enter current air quality readings from your area*")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            user_input['CO(GT)'] = st.number_input("CO (ppm)", min_value=0.0, max_value=50.0, value=2.6, step=0.1)
            user_input['NMHC(GT)'] = st.number_input("NMHC (µg/m³)", min_value=0.0, max_value=500.0, value=150.0, step=1.0)
            user_input['C6H6(GT)'] = st.number_input("Benzene (µg/m³)", min_value=0.0, max_value=50.0, value=11.9, step=0.1)
            user_input['NOx(GT)'] = st.number_input("NOx (ppb)", min_value=0.0, max_value=500.0, value=166.0, step=1.0)
        
        with col2:
            user_input['PT08.S1(CO)'] = st.number_input("CO Sensor", min_value=0.0, max_value=2000.0, value=1360.0, step=1.0)
            user_input['PT08.S2(NMHC)'] = st.number_input("NMHC Sensor", min_value=0.0, max_value=2000.0, value=1046.0, step=1.0)
            user_input['PT08.S3(NOx)'] = st.number_input("NOx Sensor", min_value=0.0, max_value=2000.0, value=1056.0, step=1.0)
            user_input['NO2(GT)'] = st.number_input("NO2 (µg/m³)", min_value=0.0, max_value=300.0, value=113.0, step=1.0)
        
        with col3:
            user_input['PT08.S4(NO2)'] = st.number_input("NO2 Sensor", min_value=0.0, max_value=2500.0, value=1692.0, step=1.0)
            user_input['PT08.S5(O3)'] = st.number_input("O3 Sensor", min_value=0.0, max_value=2000.0, value=1268.0, step=1.0)
            user_input['T'] = st.number_input("Temperature (°C)", min_value=-20.0, max_value=50.0, value=13.6, step=0.1)
            user_input['RH'] = st.number_input("Relative Humidity (%)", min_value=0.0, max_value=100.0, value=48.9, step=0.1)
            user_input['AH'] = st.number_input("Absolute Humidity", min_value=0.0, max_value=2.0, value=0.7578, step=0.001)
    
    with tab2:
        st.subheader("Weather Conditions")
        st.markdown("*Current weather information*")
        
        col1, col2 = st.columns(2)
        
        with col1:
            user_input['Data.Temperature.Avg Temp'] = st.number_input("Avg Temperature (°C)", min_value=-20.0, max_value=50.0, value=20.0, step=0.1)
            user_input['Data.Temperature.Max Temp'] = st.number_input("Max Temperature (°C)", min_value=-20.0, max_value=50.0, value=25.0, step=0.1)
            user_input['Data.Temperature.Min Temp'] = st.number_input("Min Temperature (°C)", min_value=-20.0, max_value=50.0, value=15.0, step=0.1)
        
        with col2:
            user_input['Data.Wind.Speed'] = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=150.0, value=10.0, step=0.1)
            user_input['Data.Precipitation'] = st.number_input("Precipitation (mm)", min_value=0.0, max_value=200.0, value=0.0, step=0.1)
    
    with tab3:
        st.subheader("Wearable Device Data")
        st.markdown("*Your personal health metrics*")
        
        col1, col2 = st.columns(2)
        
        with col1:
            user_input['steps'] = st.number_input("Steps Today", min_value=0, max_value=50000, value=4530, step=100)
            user_input['calories_burned'] = st.number_input("Calories Burned", min_value=0.0, max_value=10000.0, value=2543.02, step=10.0)
            user_input['distance_km'] = st.number_input("Distance (km)", min_value=0.0, max_value=100.0, value=16.1, step=0.1)
        
        with col2:
            user_input['active_minutes'] = st.number_input("Active Minutes", min_value=0, max_value=1440, value=613, step=1)
            user_input['sleep_hours'] = st.number_input("Sleep Hours", min_value=0.0, max_value=24.0, value=1.5, step=0.1)
            user_input['heart_rate_avg'] = st.number_input("Avg Heart Rate (bpm)", min_value=30, max_value=220, value=176, step=1)
    
    st.markdown("---")
    
    # Prediction button
    if st.button("🔍 Assess Health Risk", type="primary", use_container_width=True):
        if model is not None:
            # Prepare input array (24 features from ALL_FEATURES)
            input_array = np.array([[user_input.get(f, 0.0) for f in ALL_FEATURES]])
            
            # Make prediction
            with st.spinner("🧠 Analyzing your data..."):
                prediction = model.predict(input_array, verbose=0)[0][0]
            
            st.markdown("---")
            
            # Display result
            risk_percentage = prediction * 100
            
            if prediction > 0.5:
                st.markdown(f'<div class="risk-high">⚠️ HIGH RISK: {risk_percentage:.1f}%</div>', unsafe_allow_html=True)
                
                st.error("""
                ### ⚠️ Health Risk Detected
                
                **Recommendations:**
                - 🏥 Consider consulting a healthcare professional
                - 🏠 Stay indoors if air quality is poor
                - 💊 Take prescribed medications
                - 📱 Monitor your symptoms closely
                """)
                
                # Identify risk factors
                st.subheader("🔍 Contributing Risk Factors")
                
                risk_factors = []
                if user_input.get('CO(GT)', 0) > 5:
                    risk_factors.append(("High CO levels", "🌫️ Air Quality"))
                if user_input.get('NO2(GT)', 0) > 100:
                    risk_factors.append(("High NO2 levels", "🌫️ Air Quality"))
                if user_input.get('heart_rate_avg', 0) > 100:
                    risk_factors.append(("Elevated heart rate", "⌚ Wearable"))
                if user_input.get('sleep_hours', 0) < 5:
                    risk_factors.append(("Insufficient sleep", "⌚ Wearable"))
                if user_input.get('Data.Temperature.Avg Temp', 0) > 35:
                    risk_factors.append(("Extreme heat", "🌤️ Weather"))
                
                if risk_factors:
                    for factor, source in risk_factors:
                        st.warning(f"**{source}:** {factor}")
                else:
                    st.info("Multiple minor factors contributing to elevated risk.")
            
            else:
                st.markdown(f'<div class="risk-low">✅ LOW RISK: {risk_percentage:.1f}%</div>', unsafe_allow_html=True)
                
                st.success("""
                ### ✅ Health Status: Good
                
                **Keep it up!**
                - 🚶 Continue staying active
                - 🥗 Maintain healthy habits
                - 😴 Get adequate sleep
                - 🌳 Enjoy outdoor activities (if air quality permits)
                """)
            
            # Show gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_percentage,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Risk Score"},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkred" if prediction > 0.5 else "darkgreen"},
                    'steps': [
                        {'range': [0, 30], 'color': "lightgreen"},
                        {'range': [30, 70], 'color': "yellow"},
                        {'range': [70, 100], 'color': "lightcoral"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        else:
            st.error("Model not available. Please train the model first.")

# ==============================================================================
# PAGE: PUBLIC HEALTH DASHBOARD
# ==============================================================================
elif page == "🗺️ Public Health Dashboard":
    st.title("🗺️ Public Health Risk Dashboard")
    st.markdown("Real-time monitoring of health risks across different regions")
    
    # Load drift data
    server_drift, client_reports = load_drift_data()
    
    st.markdown("---")
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Active Nodes", "3", "Connected")
    
    with col2:
        if not server_drift.empty:
            total_alerts = len(server_drift)
            st.metric("Drift Alerts", total_alerts, "Last 24h")
        else:
            st.metric("Drift Alerts", "0", "No data")
    
    with col3:
        st.metric("Model Version", "1.0", "Latest")
    
    with col4:
        st.metric("Last Update", "Just now", "Live")
    
    st.markdown("---")
    
    # Drift timeline
    if not server_drift.empty:
        st.subheader("📈 Drift Detection Timeline")
        
        fig = px.line(
            server_drift,
            x='round',
            y='avg_drift_score',
            title='Average Drift Score Across Rounds',
            labels={'round': 'Training Round', 'avg_drift_score': 'Drift Score'},
            markers=True
        )
        fig.add_hline(y=0.15, line_dash="dash", line_color="red", annotation_text="Threshold")
        st.plotly_chart(fig, use_container_width=True)
        
        # Show detailed drift table
        st.subheader("📊 Drift Alerts Details")
        
        display_df = server_drift[['timestamp', 'round', 'drifted_clients', 'drift_percentage', 'avg_drift_score']]
        display_df['drift_percentage'] = (display_df['drift_percentage'] * 100).round(2).astype(str) + '%'
        display_df['avg_drift_score'] = display_df['avg_drift_score'].round(4)
        
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    else:
        st.info("📊 No drift data available yet. Run the federated learning system to generate data.")
    
    st.markdown("---")
    
    # Regional heat map (simulated)
    st.subheader("🗺️ Regional Risk Map")
    
    # Simulate regional data
    regions = pd.DataFrame({
        'Region': ['North', 'South', 'East', 'West', 'Central'],
        'Risk_Score': [0.3, 0.7, 0.5, 0.2, 0.6],
        'Population': [500000, 750000, 600000, 450000, 800000]
    })
    
    fig = px.bar(
        regions,
        x='Region',
        y='Risk_Score',
        color='Risk_Score',
        color_continuous_scale=['green', 'yellow', 'red'],
        title='Health Risk by Region',
        labels={'Risk_Score': 'Risk Score (0-1)'}
    )
    st.plotly_chart(fig, use_container_width=True)

# ==============================================================================
# PAGE: MODEL PERFORMANCE
# ==============================================================================
elif page == "📊 Model Performance":
    st.title("📊 Model Performance Analytics")
    
    # === DEBUG SECTION - TEMPORARY ===
    st.subheader("🔧 Debug Information")
    
    with st.expander("🔍 Click to see MLflow debug info", expanded=True):
        mlflow_data = load_mlflow_metrics()
        
        if not mlflow_data.empty:
            st.write("**✅ MLflow data found!**")
            st.write(f"Number of runs: {len(mlflow_data)}")
            
            # Show all columns
            st.write("**Available columns:**")
            st.write(mlflow_data.columns.tolist())
            
            # Show first run details
            st.write("**Latest run data:**")
            latest_run = mlflow_data.iloc[0]
            st.json(latest_run.to_dict())
            
            # Try to access MLflow client
            run_id = latest_run.get('run_id')
            st.write(f"**Run ID:** {run_id}")
            
            # Try different MLflow paths
            st.write("**Testing MLflow paths:**")
            
            possible_uris = [
                "file:./mlruns",
                "file:../mlruns", 
                "file:/app/mlruns",
                "./mlruns",
                "../mlruns",
                "/app/mlruns"
            ]
            
            for uri in possible_uris:
                try:
                    mlflow.set_tracking_uri(uri)
                    client = mlflow.tracking.MlflowClient()
                    
                    # Try to get metric history
                    history = client.get_metric_history(run_id, "train_accuracy")
                    
                    if history:
                        st.success(f"✅ **FOUND DATA at:** {uri}")
                        st.write(f"   Metrics found: {len(history)} data points")
                        
                        # Show the data
                        for h in history[:3]:  # Show first 3
                            st.write(f"   Round {h.step}: {h.value:.4f}")
                        
                        break
                    else:
                        st.warning(f"⚠️ Path exists but no metrics: {uri}")
                        
                except Exception as e:
                    st.error(f"❌ Failed: {uri} - {str(e)[:100]}")
        else:
            st.error("❌ No MLflow data found")
    
    st.markdown("---")
    # === END DEBUG ===

# ==============================================================================
# PAGE: DRIFT MONITORING
# ==============================================================================
elif page == "⚠️ Drift Monitoring":
    st.title("⚠️ Data Drift Monitoring")
    st.markdown("Track data distribution changes across federated nodes")
    
    # Load drift data
    server_drift, client_reports = load_drift_data()
    
    if not server_drift.empty:
        st.success(f"✅ Monitoring {len(server_drift)} drift events")
        
        st.markdown("---")
        
        # Drift summary
        st.subheader("📊 Drift Summary")
        
        col1, col2 = st.columns(2)
        
        with col1:
            total_drifts = len([a for a in server_drift.to_dict('records') if a.get('drifted_clients')])
            st.metric("Total Drift Events", total_drifts)
            
            max_drift = server_drift['avg_drift_score'].max()
            st.metric("Max Drift Score", f"{max_drift:.4f}")
        
        with col2:
            avg_drift = server_drift['avg_drift_score'].mean()
            st.metric("Avg Drift Score", f"{avg_drift:.4f}")
            
            latest = server_drift.iloc[-1]
            st.metric("Latest Round", int(latest['round']))
        
        st.markdown("---")
        
        # Detailed client reports
        if client_reports:
            st.subheader("🔍 Detailed Client Reports")
            
            for report in client_reports[-5:]:  # Show last 5
                with st.expander(f"📄 {report['node']} - Round {report['round']} ({report['timestamp'][:19]})"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Drift Detected", "Yes" if report['drift_detected'] else "No")
                        st.metric("Max Drift", f"{report['max_drift']:.4f}")
                    
                    with col2:
                        st.metric("Avg Drift", f"{report['avg_drift']:.4f}")
                        st.metric("Drifted Features", len(report['drifted_features']))
                    
                    if report['drifted_features']:
                        st.write("**Drifted Features:**")
                        df_drifted = pd.DataFrame(report['drifted_features'])
                        st.dataframe(df_drifted, use_container_width=True, hide_index=True)
    
    else:
        st.info("📊 No drift data available. Run the federated learning system to collect drift metrics.")

# ==============================================================================
# FOOTER
# ==============================================================================
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='text-align: center; color: gray; font-size: 0.8rem;'>
    <p>Federated Health Monitor v1.0</p>
    <p>Powered by TensorFlow + Flower</p>
    <p>MLOps Project 2024</p>
</div>
""", unsafe_allow_html=True)