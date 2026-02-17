import streamlit as st
import torch
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from datetime import datetime
from models.decision_transformer.opc_decision_transformer import OPC_DecisionTransformer
from models.decision_transformer.policy_utils import get_pareto_action
from models.decision_transformer.physics_validator import apply_industrial_logic

# --- 1. CONFIG & ASSETS ---
st.set_page_config(page_title="CemFormer-X Digital Twin", layout="wide", page_icon="🏗️")

@st.cache_resource
def load_digital_twin_assets():
    project_root = os.path.dirname(os.path.abspath(__file__))
    # Ensure these .npy files exist from your train_dt.py run
    mean = np.load(os.path.join(project_root, 'models', 'mean.npy'))
    std = np.load(os.path.join(project_root, 'models', 'std.npy'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = OPC_DecisionTransformer(state_dim=20, act_dim=20).to(device)
    model.load_state_dict(torch.load(os.path.join(project_root, 'models', 'decision_transformer', 'trained_dt.pt'), map_location=device))
    model.eval()
    return model, mean, std, device

model, mean, std, device = load_digital_twin_assets()

# --- 2. SIDEBAR COMMANDS ---
with st.sidebar:
    st.title("🏭 Command Center")
    alpha = st.select_slider("Sustainability vs Profit (Alpha)", options=np.round(np.arange(0, 1.1, 0.1), 1), value=0.5)
    
    with st.expander("🧪 Material Chemistry", expanded=True):
        cao = st.slider("CaO (Lime)", 60.0, 70.0, 64.2)
        sio2 = st.slider("SiO2 (Silica)", 18.0, 25.0, 21.3)
        lsf = st.slider("LSF Target", 90.0, 100.0, 95.0)

    execute = st.button("⚡ EXECUTE DIGITAL TWIN", use_container_width=True)

# --- 3. DASHBOARD TABS ---
tabs = st.tabs(["🏭 Live Twin", "📊 Historian", "🚛 Logistics Optimizer"])

# --- 3. DASHBOARD TABS ---
tabs = st.tabs(["🏭 Live Twin", "📊 Historian", "🚛 Logistics Optimizer"])

with tabs[0]:
    if execute:
        # 20-Feature State Vector
        raw_state = np.array([[
            alpha, cao, sio2, 5.5, 3.4, lsf, 2.1, 1.6, 95.0, 
            4.5, 200.0, 0.11, 0.05, 45.0, 60.0, 1450.0, 
            62.0, 14.0, 1500.0, 54.0 
        ]], dtype=np.float32)

        # AI Prediction
        raw_action = get_pareto_action(model, torch.tensor(raw_state).to(device), torch.zeros((1, 20, 20), device=device), alpha)
        
        # Store in SESSION STATE so other tabs can see it
        st.session_state['res'] = apply_industrial_logic(raw_action, ['alpha', 'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'LSF', 'SM', 'AM', 'lagged_LSF', 'kiln_speed', 'feed_rate', 'coal_ratio', 'waste_ratio', 'primary_air_flow', 'tertiary_air_flow', 'kiln_temp', 'Alite_C3S_pct', 'Belite_C2S_pct', 'total_CO2_kg', 'exergy_efficiency_pct']).cpu().numpy().squeeze()

    # Only display if 'res' exists in memory
    if 'res' in st.session_state:
        res = st.session_state['res']
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Production", f"{res[10]:.1f} t/h", delta="Feed Rate")
        c2.metric("Quality (C3S)", f"{res[16]:.2f}%")
        c3.metric("Kiln Heat", f"{res[15]:.0f}°C")
        c4.metric("CO2 Efficiency", f"{res[18]:.0f} kg")

        st.subheader("🔥 Zone Thermal Profile")
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number", value = res[15],
            gauge = {'axis': {'range': [1350, 1550]}, 'bar': {'color': "darkred"}}))
        st.plotly_chart(fig_gauge, use_container_width=True)
    else:
        st.info("👈 Please click 'Execute Digital Twin' to generate live data.")

with tabs[1]:
    st.subheader("📈 Performance Stability Trends")
    if os.path.exists("simulation_logs.csv"):
        log_df = pd.read_csv("simulation_logs.csv").tail(100)
        st.line_chart(log_df, x='timestamp', y=['quality_c3s', 'emissions_kg'])

with tabs[2]:
    st.subheader("🚛 Scope 3 Fleet Optimization")
    # Check if 'res' exists before using it to avoid the NameError
    if 'res' in st.session_state:
        current_res = st.session_state['res']
        st.info(f"AI Optimized Production: {current_res[10]*0.5:.1f} Tons ready for dispatch.")
        truck_data = pd.DataFrame({
            'Truck ID': ['T-901', 'T-904', 'T-907'],
            'Route Efficiency': ['94%', '88%', '91%'],
            'Carbon Saving': ['12.4 kg', '8.2 kg', '10.5 kg']
        })
        st.table(truck_data)
    else:
        st.warning("⚠️ No production data available. Run the Digital Twin in the first tab.")