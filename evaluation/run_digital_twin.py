import sys
import os
import torch
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

# --- 1. SETUP PATHS & IMPORTS ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = Path(current_dir).parent

if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from models.decision_transformer.opc_decision_transformer import OPC_DecisionTransformer
from models.decision_transformer.policy_utils import get_pareto_action
from models.decision_transformer.physics_validator import apply_industrial_logic

# --- 2. LOAD EVERYTHING ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = project_root / 'models' / 'decision_transformer' / 'trained_dt.pt'
SURROGATE_DIR = project_root / 'baselines' / 'xgboost_surrogates' / 'saved_models'

# Load the Digital Twin "Referees"
quality_mdl = joblib.load(SURROGATE_DIR / 'quality_surrogate.pkl')
emissions_mdl = joblib.load(SURROGATE_DIR / 'emissions_surrogate.pkl')

# Load the AI Brain
model = OPC_DecisionTransformer(state_dim=20, act_dim=20).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# --- 3. CONFIGURATION ---
feature_names = [
    'alpha', 'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'LSF', 'SM', 'AM', 'lagged_LSF',
    'kiln_speed', 'feed_rate', 'coal_ratio', 'waste_ratio',
    'primary_air_flow', 'tertiary_air_flow', 'kiln_temp',
    'Alite_C3S_pct', 'Belite_C2S_pct', 'total_CO2_kg', 'exergy_efficiency_pct'
]

# Standard Factory Starting Point
INITIAL_STATE = torch.tensor([[[
    0.5, 64.2, 21.3, 5.5, 3.4, 95.0, 2.1, 1.6, 95.0,
    4.5, 200.0, 0.11, 0.05, 45.0, 60.0, 1450.0, 62.0, 14.0, 1500.0, 54.0
]]], dtype=torch.float32).to(device)

# --- 4. THE DIGITAL TWIN SIMULATION ---
def run_simulation(alpha=0.8, steps=24):
    print(f"🚀 Starting Digital Twin for Alpha={alpha}...")
    
    # 1. Initialize State and force Alpha into the first column
    current_state = INITIAL_STATE.clone()
    current_state[0, 0, 0] = alpha 
    
    history = torch.zeros((1, 20, 20), device=device)
    results = []

    for t in range(steps):
        # 2. Get AI Decision
        action = get_pareto_action(model, current_state, history, alpha)
        
        # 3. Apply Safety and force Alpha to stay at your chosen setting
        guarded_action = apply_industrial_logic(action, feature_names)
        guarded_action[0, 0] = alpha # 👈 This ensures the AI doesn't "forget" the goal
        
        # 4. Predict Outcomes
        act_np = guarded_action.cpu().numpy().reshape(1, -1)
        df_step = pd.DataFrame(act_np, columns=feature_names)
        q_out = quality_mdl.predict(df_step)[0]
        e_out = emissions_mdl.predict(df_step)[0]
        
        results.append({'Step': t, 'Quality': q_out, 'Emissions': e_out})

        # 5. Corrected 3D Memory Update
        action_step = guarded_action.unsqueeze(1) # Becomes [1, 1, 20]
        history = torch.cat([history[:, 1:, :], action_step], dim=1)
        current_state = action_step

    return pd.DataFrame(results)
# --- 5. EXECUTE & SHOW SUCCESS ---
if __name__ == "__main__":
    final_df = run_simulation(alpha=0.8)
    print("\n" + "="*40)
    print("🏆 DIGITAL TWIN FINAL REPORT")
    print("="*40)
    print(f"📊 AVG QUALITY: {final_df['Quality'].mean():.2f}%")
    print(f"📊 AVG EMISSIONS: {final_df['Emissions'].mean():.2f} kg/ton")
    print("="*40)