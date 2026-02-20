# ============================================================================
# STREAMLIT_APP.PY - FIXED - Correct Feature Count + Error Handling
# ============================================================================
# Command: streamlit run streamlit_app.py

import sys
import os
from pathlib import Path
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
import traceback

# Get the path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# ============================================================================
# IMPORTS
# ============================================================================

try:
    from Dashboard.dashboard import ManufacturingDashboard
except ImportError:
    try:
        from dashboard import ManufacturingDashboard
    except ImportError:
        st.error("❌ Cannot find dashboard module")
        st.stop()

ExplainabilityAnalyzer = None
try:
    from explainability.explainability import ExplainabilityAnalyzer
except ImportError:
    ExplainabilityAnalyzer = None

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="CemFormer-X Manufacturing",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# STYLING
# ============================================================================

st.markdown("""
<style>
    .metric-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD DASHBOARD
# ============================================================================

@st.cache_resource
def load_dashboard():
    try:
        dashboard = ManufacturingDashboard()
        return dashboard
    except Exception as e:
        st.error(f"❌ Error loading dashboard: {str(e)}")
        st.error(traceback.format_exc())
        raise

try:
    dash = load_dashboard()
except Exception as e:
    st.error("❌ Failed to load models!")
    st.error("Check that model files exist:")
    st.error("  - D:/arpit/cemformer/models/decision_transformer/policy_model.pth")
    st.error("  - D:/arpit/cemformer/data/trajectories/scaler.pkl")
    st.stop()

# ============================================================================
# HEADER
# ============================================================================

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.title("🏭 CemFormer-X")
    st.subheader("AI-Guided Manufacturing Optimization")

st.markdown("---")

# ============================================================================
# SIDEBAR: INPUT CONTROLS
# ============================================================================

st.sidebar.header("📊 Input Parameters")

# Raw Material Chemistry (4 features)
st.sidebar.subheader("🧪 Raw Material Chemistry")
cao = st.sidebar.slider("CaO (%)", 62.0, 67.0, 64.5, step=0.1)
sio2 = st.sidebar.slider("SiO₂ (%)", 19.0, 24.0, 21.2, step=0.1)
al2o3 = st.sidebar.slider("Al₂O₃ (%)", 4.5, 7.5, 5.8, step=0.1)
fe2o3 = st.sidebar.slider("Fe₂O₃ (%)", 2.5, 4.5, 3.2, step=0.1)

# ✅ FIX 1: Add derived chemistry features (4 more)
# These are calculated from raw materials
lsf = st.sidebar.slider("LSF (Lime Saturation Factor)", 0.90, 1.00, 0.98, step=0.01)
sm = st.sidebar.slider("SM (Silica Modulus)", 2.0, 3.0, 2.5, step=0.1)
am = st.sidebar.slider("AM (Alumina Modulus)", 2.0, 3.0, 2.4, step=0.1)
lagged_lsf = st.sidebar.slider("Lagged LSF (previous step)", 0.90, 1.00, 0.97, step=0.01)

# Combine all chemistry: 8 features
chemistry_state = [cao, sio2, al2o3, fe2o3, lsf, sm, am, lagged_lsf]

# Current Operating State (5 features)
st.sidebar.subheader("⚙️ Current Operating State")
kiln_speed = st.sidebar.slider("Kiln Speed (RPM)", 2.0, 5.0, 4.0, step=0.1)
feed_rate = st.sidebar.slider("Feed Rate (tph)", 50, 200, 150, step=5)
coal_ratio = st.sidebar.slider("Coal Ratio", 0.05, 0.35, 0.25, step=0.01)
waste_ratio = st.sidebar.slider("Waste Ratio", 0.0, 0.15, 0.10, step=0.01)
kiln_temp = st.sidebar.slider("Kiln Temperature (°C)", 1400, 1500, 1445, step=5)

# ✅ FIX 2: Operational state with 5 features (total: 8 + 5 = 13)
operational_state = [kiln_speed, feed_rate, coal_ratio, waste_ratio, kiln_temp]

# Strategic Objective
st.sidebar.subheader("⚖️ Strategic Objective")
alpha = st.sidebar.slider(
    "Profit ← → Sustainability",
    min_value=0.0,
    max_value=1.0,
    value=0.5,
    step=0.05,
    help="0.0 = Maximize Profit | 0.5 = Balanced | 1.0 = Maximize Sustainability"
)

if alpha < 0.3:
    st.sidebar.info("🟢 PROFIT FOCUSED")
elif alpha < 0.7:
    st.sidebar.info("🟡 BALANCED APPROACH")
else:
    st.sidebar.info("🟢 SUSTAINABILITY FOCUSED")

# ============================================================================
# MAIN CONTENT: AI RECOMMENDATION
# ============================================================================

st.header("🤖 AI Recommendation")

# Get prediction
rec = dash.predict_optimal_controls(chemistry_state, operational_state, alpha)

# ✅ FIX 3: Check if prediction was successful BEFORE accessing rec['actions']
if rec['status'] != 'success':
    st.error(f"❌ Prediction Error: {rec['message']}")
    st.info("💡 This might be a feature mismatch. Check that all sliders are set correctly.")
    st.stop()

# Display recommended actions
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "🔄 Kiln Speed",
        f"{rec['actions']['kiln_speed']:.2f} RPM",
        f"Δ {rec['actions']['kiln_speed'] - kiln_speed:+.2f}"
    )

with col2:
    st.metric(
        "📦 Feed Rate",
        f"{rec['actions']['feed_rate']:.0f} tph",
        f"Δ {rec['actions']['feed_rate'] - feed_rate:+.0f}"
    )

with col3:
    st.metric(
        "⛽ Coal Ratio",
        f"{rec['actions']['coal_ratio']:.3f}",
        f"Δ {rec['actions']['coal_ratio'] - coal_ratio:+.3f}"
    )

with col4:
    st.metric(
        "🎯 Confidence",
        f"{rec['scores']['confidence']*100:.0f}%"
    )

# ============================================================================
# PREDICTED OUTCOMES
# ============================================================================

st.header("📈 Predicted Outcomes")

col1, col2, col3, col4 = st.columns(4)

with col1:
    c3s_pct = rec['predictions']['c3s']
    quality_ok = "✅ Good" if c3s_pct >= 55 else "❌ Low"
    st.metric("C3S Quality", f"{c3s_pct:.1f}%", quality_ok)

with col2:
    co2_tons = rec['predictions']['co2'] / 1000000
    st.metric("CO₂ Emissions", f"{co2_tons:.2f}M kg")

with col3:
    profit = rec['predictions']['profit']
    st.metric("Est. Profit", f"${profit:.0f}/ton")

with col4:
    sust = rec['scores']['sustainability_score']
    st.metric("Sustainability", f"{sust:.1%}")

# ============================================================================
# MULTI-OBJECTIVE TRADE-OFF
# ============================================================================

st.header("⚙️ Multi-Objective Trade-off")

# Compute Pareto frontier
pareto = dash.predict_pareto_frontier(chemistry_state, operational_state)
pareto_df = pd.DataFrame(pareto)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Profit vs Emissions Frontier")
    
    if len(pareto_df) > 0:
        fig = go.Figure()
        
        # Add frontier curve
        fig.add_trace(go.Scatter(
            x=pareto_df['co2'],
            y=pareto_df['profit'],
            mode='lines+markers',
            name='Pareto Frontier',
            line=dict(color='blue', width=2),
            marker=dict(size=8)
        ))
        
        # Highlight current point
        current_idx = int(alpha * 10)
        if current_idx < len(pareto_df):
            fig.add_trace(go.Scatter(
                x=[pareto_df.iloc[current_idx]['co2']],
                y=[pareto_df.iloc[current_idx]['profit']],
                mode='markers',
                name=f'Current (α={alpha:.1f})',
                marker=dict(size=15, color='red', symbol='star')
            ))
        
        fig.update_layout(
            title="Production Cost vs Emissions",
            xaxis_title="CO₂ Emissions (kg)",
            yaxis_title="Profit ($/tonne)",
            hovermode='closest',
            height=400,
            template='plotly_white'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ Could not compute Pareto frontier")

with col2:
    st.subheader("Objective Balance")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Profit Weight", f"{alpha*100:.0f}%")
    with col_b:
        st.metric("Sustainability Weight", f"{(1-alpha)*100:.0f}%")
    
    st.divider()
    
    if len(pareto_df) > 0:
        st.subheader("Frontier Range")
        
        min_profit = pareto_df['profit'].min()
        max_profit = pareto_df['profit'].max()
        min_co2 = pareto_df['co2'].min()
        max_co2 = pareto_df['co2'].max()
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**Max Profit:**")
            st.write(f"  Profit: ${max_profit:.0f}/ton")
            st.write(f"  CO₂: {max_co2/1e6:.2f}M kg")
        
        with col_b:
            st.write("**Min CO₂:**")
            st.write(f"  Profit: ${min_profit:.0f}/ton")
            st.write(f"  CO₂: {min_co2/1e6:.2f}M kg")

# ============================================================================
# DECISION EXPLANATION
# ============================================================================

st.header("🔍 Decision Explanation")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Recommendation Rationale")
    
    exp = rec['explanation']
    st.write(f"**{exp['recommendation']}**")
    st.write(f"Reasoning: {exp['reasoning']}")
    
    st.write("**Key Factors:**")
    for factor in exp['factors_influencing']:
        st.write(f"  • {factor}")

with col2:
    st.subheader("📊 Prediction Confidence")
    
    confidence = rec['scores']['confidence']
    quality_score = rec['scores']['quality_score']
    sustainability_score = rec['scores']['sustainability_score']
    
    st.write(f"**Overall Confidence:** {confidence*100:.0f}%")
    st.write(f"**Quality Score:** {quality_score*100:.0f}%")
    st.write(f"**Sustainability Score:** {sustainability_score*100:.0f}%")
    
    st.progress(confidence, text=f"Model Confidence: {confidence*100:.0f}%")

# ============================================================================
# WHAT-IF SCENARIOS
# ============================================================================

st.header("🧪 Scenario Testing")

st.subheader("Test Different Conditions")

col1, col2 = st.columns(2)

with col1:
    scenario_cao = st.number_input("Test CaO %", 62.0, 67.0, cao, step=0.1)
    scenario_temp = st.number_input("Test Temperature (°C)", 1400, 1500, kiln_temp, step=5)
    
    if st.button("Run Scenario", key="scenario"):
        scenario_chemistry = [scenario_cao, sio2, al2o3, fe2o3, lsf, sm, am, lagged_lsf]
        scenario_ops = [kiln_speed, feed_rate, coal_ratio, waste_ratio, scenario_temp]
        
        scenario_rec = dash.predict_optimal_controls(scenario_chemistry, scenario_ops, alpha)
        
        if scenario_rec['status'] == 'success':
            st.success("✅ Scenario Analyzed")
            
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Kiln Speed", f"{scenario_rec['actions']['kiln_speed']:.2f} RPM")
            with col_b:
                st.metric("C3S Quality", f"{scenario_rec['predictions']['c3s']:.1f}%")
            with col_c:
                st.metric("CO₂", f"{scenario_rec['predictions']['co2']/1e6:.2f}M kg")
        else:
            st.error(f"❌ Scenario Error: {scenario_rec['message']}")

with col2:
    st.info("💡 **Tip:** Adjust chemistry or conditions to see how recommendations change")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.caption("🟢 System Status: OPERATIONAL")
with col2:
    st.caption("⚡ Last Update: Real-time")
with col3:
    st.caption("🌍 Sustainability: Optimized")

# ============================================================================
# DEBUG INFO
# ============================================================================

if st.sidebar.checkbox("📊 Show Raw Data"):
    st.sidebar.subheader("Debug Info")
    st.sidebar.write(f"Chemistry State (8): {chemistry_state}")
    st.sidebar.write(f"Operational State (5): {operational_state}")
    st.sidebar.write(f"Total Features: {len(chemistry_state) + len(operational_state)}")
    st.sidebar.write(f"Alpha: {alpha}")
    st.sidebar.write(f"Features loaded: {len(dash.features)}")
