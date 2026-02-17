import sys
import os
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib 
from pathlib import Path

# --- 1. SETUP & PATHS ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = Path(current_dir).parent if Path(current_dir).name == 'evaluation' else Path(current_dir)

if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from models.decision_transformer.opc_decision_transformer import OPC_DecisionTransformer
from models.decision_transformer.policy_utils import get_pareto_action

# Define Paths
MODEL_PATH = project_root / 'models' / 'decision_transformer' / 'trained_dt.pt'
SURROGATE_DIR = project_root / 'baselines' / 'xgboost_surrogates' / 'saved_models'

# Load Surrogates
quality_surrogate = joblib.load(SURROGATE_DIR / 'quality_surrogate.pkl')
emissions_surrogate = joblib.load(SURROGATE_DIR / 'emissions_surrogate.pkl')

# --- 2. DEFINE INITIAL STATE & BOUNDS ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Baseline factory settings from factory_trajectories.csv
INITIAL_STATE = torch.tensor([[[
    0.5, 64.2, 21.3, 5.5, 3.4,    # alpha, oxides
    95.0, 2.1, 1.6, 95.0,          # moduli
    4.5, 200.0, 0.11, 0.05,        # control
    45.0, 60.0, 1450.0,            # sensors
    62.0, 14.0, 1500.0, 54.0       # outputs
]]], dtype=torch.float32).to(device)

MIN_BOUNDS = torch.tensor([0.1, 60, 18, 4, 2, 85, 1.5, 1.0, 85, 3.5, 190, 0.05, 0.0, 30, 40, 1420, 30, 5, 400, 30], device=device)
MAX_BOUNDS = torch.tensor([0.9, 68, 25, 7, 5, 110, 3.5, 2.5, 110, 5.5, 280, 0.20, 0.6, 60, 80, 1600, 90, 30, 4000, 80], device=device)

feature_names = [
    'alpha', 'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'LSF', 'SM', 'AM', 'lagged_LSF',
    'kiln_speed', 'feed_rate', 'coal_ratio', 'waste_ratio',
    'primary_air_flow', 'tertiary_air_flow', 'kiln_temp',
    'Alite_C3S_pct', 'Belite_C2S_pct', 'total_CO2_kg', 'exergy_efficiency_pct'
]

# --- 3. INITIALIZE MODEL & RUN SIMULATION ---
# Initialize the brain before the loop
model = OPC_DecisionTransformer(state_dim=20, act_dim=20).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

results = []
print(f"🚀 Running Comparative Simulation: Original vs. Unforced AI...")

for mode in ['Original (Standard)', 'Cemformer-X (AI)']:
    current_state = INITIAL_STATE.clone() 
    history = torch.zeros((1, 20, 20), device=device) 

    for t in range(24):
        if mode == 'Cemformer-X (AI)':
            with torch.no_grad():
                action_seq = get_pareto_action(model, current_state, history, alpha=0.5)
                action = action_seq[:, -1, :] 
                action = torch.clip(action, min=MIN_BOUNDS, max=MAX_BOUNDS)
        else:
            # Keeps the 2D shape [1, 20]
            action = INITIAL_STATE[0, :, :] 

        # Predict Outcomes
        act_np = action.detach().cpu().numpy().reshape(1, -1)
        df_step = pd.DataFrame(act_np, columns=feature_names)
        
        q_val = quality_surrogate.predict(df_step)[0]
        e_val = emissions_surrogate.predict(df_step)[0]
        exergy = df_step['exergy_efficiency_pct'].values[0]

        results.append({'Mode': mode, 'Quality': q_val, 'Emissions': e_val, 'Exergy': exergy})
        
        # Expand back to 3D for history
        action_for_history = action.unsqueeze(1) if action.dim() == 2 else action
        
        history = torch.cat([history[:, 1:, :], action_for_history], dim=1)
        current_state = action_for_history

# --- 4. RADAR CHART VISUALIZATION ---
df_compare = pd.DataFrame(results)
avg_results = df_compare.groupby('Mode').mean()

def normalize_radar(row):
    return [
        row['Quality'] / 70.0, 
        1 - (row['Emissions'] / 2000.0), 
        row['Exergy'] / 100.0,
        0.8  # Stability score
    ]

categories = ['Quality (C3S)', 'Carbon Reduction', 'Exergy Efficiency', 'Thermal Stability']
baseline_scores = normalize_radar(avg_results.loc['Original (Standard)'])
ai_scores = normalize_radar(avg_results.loc['Cemformer-X (AI)'])

label_loc = np.linspace(start=0, stop=2 * np.pi, num=len(categories), endpoint=False)
plt.figure(figsize=(9, 9))
plt.subplot(polar=True)

plt.plot(label_loc, baseline_scores, label='Original Factory', color='grey', linewidth=2, linestyle='--')
plt.fill(label_loc, baseline_scores, color='grey', alpha=0.1)

plt.plot(label_loc, ai_scores, label='Cemformer-X Predicted', color='#1f77b4', linewidth=4)
plt.fill(label_loc, ai_scores, color='#1f77b4', alpha=0.2)

plt.title('Performance Gap: Original vs. AI Prediction', size=18, y=1.1, fontweight='bold')
plt.thetagrids(np.degrees(label_loc), labels=categories, fontsize=12, fontweight='bold')
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

output_path = project_root / 'results' / 'figures' / 'spider_comparison.png'
os.makedirs(output_path.parent, exist_ok=True)
plt.savefig(output_path, dpi=300)
print(f"✅ SUCCESS: Spider Chart saved to {output_path}")