import torch
import numpy as np
import pandas as pd
from pathlib import Path
import os
from datetime import datetime

# Internal Project Imports
from models.decision_transformer.opc_decision_transformer import OPC_DecisionTransformer
from models.decision_transformer.policy_utils import get_pareto_action
from models.decision_transformer.physics_validator import apply_industrial_logic
from baselines.ddqn_hungarian.logistics_engine import LogisticsEngine

def log_simulation_results(data_row):
    """Saves simulation steps to a CSV for internship reporting."""
    log_file = "simulation_logs.csv"
    df = pd.DataFrame([data_row])
    # Append if file exists, otherwise create with header
    if not os.path.isfile(log_file):
        df.to_csv(log_file, index=False)
    else:
        df.to_csv(log_file, mode='a', header=False, index=False)

def run_closed_loop_system(alpha_preference=0.7):
    print(f"--- [CemFormer-X] 2026 Digital Twin Execution (Alpha: {alpha_preference}) ---")
    
    # 1. INITIALIZE ENGINES
    logistics = LogisticsEngine(num_trucks=5)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 2. FEATURE DEFINITION
    feature_names = [
        'alpha', 'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'LSF', 'SM', 'AM', 'lagged_LSF',
        'kiln_speed', 'feed_rate', 'coal_ratio', 'waste_ratio',
        'primary_air_flow', 'tertiary_air_flow', 'kiln_temp',
        'Alite_C3S_pct', 'Belite_C2S_pct', 'total_CO2_kg', 'exergy_efficiency_pct'
    ]

    # 3. KILN PRODUCTION OPTIMIZATION
    model = OPC_DecisionTransformer(state_dim=20, act_dim=20).to(device)
    model.load_state_dict(torch.load('models/decision_transformer/trained_dt.pt', map_location=device))
    model.eval()

    # Starting from industrial baseline
    initial_raw_state = torch.tensor([[[
        alpha_preference, 64.2, 21.3, 5.5, 3.4, 95.0, 2.1, 1.6, 95.0, 
        4.5, 200.0, 0.11, 0.05, 
        45.0, 60.0, 1450.0, 
        62.0, 14.0, 1500.0, 54.0 
    ]]], dtype=torch.float32).to(device)

    # Get AI Decision
    raw_action = get_pareto_action(model, initial_raw_state, torch.zeros((1, 1, 20), device=device), alpha=alpha_preference)
    
    # APPLY PHYSICS VALIDATOR
    guarded_action = apply_industrial_logic(raw_action, feature_names)
    
    # Extract Production Metrics
    feed_rate = guarded_action[0, 10].item() 
    kiln_temp = guarded_action[0, 15].item()
    quality_c3s = guarded_action[0, 16].item()
    co2_val = guarded_action[0, 18].item()
    
    produced_qty = feed_rate * 0.5 
    print(f"[Factory] Production Guarded: {produced_qty:.2f} Tons | Quality: {quality_c3s:.2f}%")

    # 4. DYNAMIC ORDER MATCHING
    orders = pd.DataFrame({
        'order_id': [8001, 8002],
        'lat': [20.6, 20.3], 'lon': [70.4, 70.2],
        'quantity': [produced_qty * 0.6, produced_qty * 0.4]
    })
    
    print("[Logistics] Executing Matching...")
    matches = logistics.get_dynamic_matching(orders)

    # 5. DISPATCH, LOGGING & MONITORING
    for match in matches:
        reward = 1.0 / (match['q_value'] + 1e-6)
        path = logistics.hybrid_routing(start_node=0, goal_node=5, order_quantity=match['quantity'])
        
        # LOGGING STEP
        log_data = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'alpha': alpha_preference,
            'kiln_temp': kiln_temp,
            'quality_c3s': quality_c3s,
            'emissions_kg': co2_val,
            'produced_tons': produced_qty,
            'truck_id': match['truck_id'],
            'reward': reward
        }
        log_simulation_results(log_data)
        
        print(f"  -> Dispatch: Truck {match['truck_id']} | Reward: {reward:.4f}")

if __name__ == "__main__":
    run_closed_loop_system(alpha_preference=0.7)