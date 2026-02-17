import sys
import os
import torch
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ==========================================
# 1. FIX PATHS & IMPORTS
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = Path(current_dir).parent 

if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from models.decision_transformer.opc_decision_transformer import OPC_DecisionTransformer
from models.decision_transformer.policy_utils import get_pareto_action
from models.decision_transformer.physics_validator import apply_industrial_logic

# ==========================================
# 2. SETUP & LOAD MODELS
# ==========================================
MODEL_PATH = project_root / 'models' / 'decision_transformer' / 'trained_dt.pt'
SURROGATE_DIR = project_root / 'baselines' / 'xgboost_surrogates' / 'saved_models'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

try:
    quality_mdl = joblib.load(SURROGATE_DIR / 'quality_surrogate.pkl')
    emissions_mdl = joblib.load(SURROGATE_DIR / 'emissions_surrogate.pkl')
    model = OPC_DecisionTransformer(state_dim=20, act_dim=20).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("✅ SUCCESS: Models and Surrogates Loaded.")
except Exception as e:
    print(f"🔴 CRITICAL ERROR: {e}")
    sys.exit()

# ==========================================
# 3. TEST SCENARIO
# ==========================================
TEST_ALPHA = 0.8  # Change to 0.2 for Sustainability Mode
STEPS = 50 
feature_names = [
    'alpha', 'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'LSF', 'SM', 'AM', 'lagged_LSF',
    'kiln_speed', 'feed_rate', 'coal_ratio', 'waste_ratio',
    'primary_air_flow', 'tertiary_air_flow', 'kiln_temp',
    'Alite_C3S_pct', 'Belite_C2S_pct', 'total_CO2_kg', 'exergy_efficiency_pct'
]

# Initial State
current_state = torch.tensor([[
    TEST_ALPHA, 64.2, 21.3, 5.5, 3.4, 95.0, 2.1, 1.6, 95.0,
    4.5, 200.0, 0.11, 0.05, 45.0, 60.0, 1450.0, 62.0, 14.0, 1500.0, 54.0
]], dtype=torch.float32).to(device)

history = torch.zeros((1, 20, 20), device=device)

# ==========================================
# 4. EXECUTION LOOP
# ==========================================
MIN_BOUNDS = torch.tensor([0.1, 60, 18, 4, 2, 85, 1.5, 1.0, 85, 4.0, 190, 0.08, 0.05, 40, 50, 1420, 50, 10, 800, 45], device=device)
MAX_BOUNDS = torch.tensor([0.9, 68, 25, 7, 5, 105, 3.5, 2.5, 105, 5.0, 240, 0.15, 0.4, 60, 75, 1500, 85, 25, 2500, 75], device=device)

print(f"🕵️ Running Digital Twin Simulation for Alpha={TEST_ALPHA}...")
results = []

for t in range(STEPS):
    # 1. AI Decision (Dynamic Scaling inside policy_utils)
    action = get_pareto_action(model, current_state, history, alpha=TEST_ALPHA)
    
    # 2. Safety Layer
    action = torch.clip(action, min=MIN_BOUNDS, max=MAX_BOUNDS)
    action = apply_industrial_logic(action, feature_names)
    
    # 3. Predict outcome via Digital Twin Surrogate
    act_np = action.detach().cpu().numpy()
    df_step = pd.DataFrame(act_np, columns=feature_names)
    q_out = quality_mdl.predict(df_step)[0]
    e_out = emissions_mdl.predict(df_step)[0]
    
    results.append({
        'Step': t, 
        'Quality': q_out, 
        'CO2': e_out,
        'Temp': df_step['kiln_temp'].values[0]
    })
    
    # 4. Shift Memory: Append action to history
    history = torch.cat([history[:, 1:, :], action.unsqueeze(1)], dim=1)
    current_state = action # Update state for next step