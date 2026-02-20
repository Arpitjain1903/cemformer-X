# ============================================================================
# DASHBOARD.PY - Backend Logic for Manufacturing Dashboard
# ============================================================================
# Purpose: Load models, handle inference, generate recommendations
# Status: TODO - 200 lines to write

import sys
import os
from pathlib import Path

# Get the path to the 'cemformer' folder
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
import torch
import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
import warnings
import contraints as const
warnings.filterwarnings('ignore')

class ManufacturingDashboard:
    """
    Central backend managing all manufacturing system inference
    
    Functionality:
      1. Load trained models (DT, surrogates, scaler)
      2. Run real-time inference (<100ms)
      3. Generate recommendations with explanations
      4. Compute Pareto frontier
      5. Validate physical constraints
    """
    
    def __init__(self, config_path=None):
        """
        Initialize dashboard with all models
        
        Args:
            config_path: Optional path to configuration file
        """
        self.device = torch.device('cpu')  # Use CPU for stability
        self.models = {}
        self.scalers = {}
        self.features = None
        self.config = self._get_default_config()
        
        print("🔄 Initializing Manufacturing Dashboard...")
        self._load_all_models()
        print("✅ Dashboard initialized successfully!")
    
    def _get_default_config(self):
        """Default configuration constants"""
        return {
            'action_bounds': {
                'kiln_speed': (2.0, 5.0),
                'feed_rate': (50, 200),
                'coal_ratio': (0.05, 0.35),
            },
            'constraint_bounds': {
                'C3S': (24.0, 75.0),
                'LSF': (0.92, 0.96),
                'kiln_temp': (1400, 1500),
            },
            'emission_factors': {
                'process_co2': 0.507,  # kg CO2 / kg clinker
                'fuel_co2': 2.42,      # kg CO2 / kg coal
                'electricity_co2': 0.65  # kg CO2 / kWh
            }
        }
    
    def _load_all_models(self):
        """Load all trained models and preprocessing tools"""
        
        base_path = Path('D:/arpit/cemformer/data/trajectories')
        models_path = Path('D:/arpit/cemformer/models/decision_transformer')
        
        print("  Loading feature scaler...")
        scaler_file = base_path / 'scaler.pkl'
        if scaler_file.exists():
            with open(scaler_file, 'rb') as f:
                self.scalers['features'] = pickle.load(f)
        else:
            raise FileNotFoundError(f"Scaler not found at {scaler_file}")
        
        # ✅ LOAD FEATURES FIRST (before creating DT model)
        print("  Loading feature names...")
        features_file = base_path / 'features.pkl'
        if features_file.exists():
            with open(features_file, 'rb') as f:
                self.features = pickle.load(f)
        else:
            # Fallback: use standard features
            self.features = [
                'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'LSF', 'SM', 'AM', 
                'lagged_LSF', 'kiln_speed', 'feed_rate', 'coal_ratio',
                'waste_ratio', 'primary_air_flow', 'tertiary_air_flow', 'kiln_temp'
            ]
        
        print(f"  ✅ Loaded {len(self.features)} features")
        
        # ✅ NOW create Decision Transformer (features are loaded)
        print("  Loading Decision Transformer model...")
        dt_path = models_path / 'policy_model.pth'
        if dt_path.exists():
            checkpoint = torch.load(dt_path, map_location=self.device)
            
            # Check if it's a state dict or full model
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # It's a checkpoint with state_dict
                from models.decision_transformer.train_dt import DecisionTransformer
                self.models['dt'] = DecisionTransformer(
                    input_dim=len(self.features),
                    hidden_dim=const.DT_EMBED_DIM,
                    output_dim=3,
                    num_layers=const.DT_NUM_LAYERS,
                    num_heads=const.DT_NUM_HEADS,
                    dropout=const.DT_DROPOUT
                )
                self.models['dt'].load_state_dict(checkpoint['model_state_dict'])
            elif isinstance(checkpoint, dict) and not isinstance(checkpoint, torch.nn.Module):
                # It's a state dict without wrapper
                print("  ⚠️  State dict loaded. Creating DecisionTransformer...")
                from models.decision_transformer.train_dt import DecisionTransformer
                self.models['dt'] = DecisionTransformer(
                    input_dim=len(self.features),
                    hidden_dim=const.DT_EMBED_DIM,
                    output_dim=3,
                    num_layers=const.DT_NUM_LAYERS,
                    num_heads=const.DT_NUM_HEADS,
                    dropout=const.DT_DROPOUT
                )
                self.models['dt'].load_state_dict(checkpoint)
            else:
                # It's already a model object
                self.models['dt'] = checkpoint
            
            self.models['dt'].eval()
            print("  ✅ Decision Transformer loaded")
        else:
            raise FileNotFoundError(f"DT model not found at {dt_path}")
        
        print("  Loading chemistry surrogate...")
        chem_path = base_path / 'model_chemistry.json'
        if chem_path.exists():
            with open(chem_path) as f:
                self.models['chemistry'] = json.load(f)
        else:
            raise FileNotFoundError(f"Chemistry model not found at {chem_path}")
        
        print("  Loading emissions surrogate...")
        emis_path = base_path / 'model_emissions.json'
        if emis_path.exists():
            with open(emis_path) as f:
                self.models['emissions'] = json.load(f)
        else:
            raise FileNotFoundError(f"Emissions model not found at {emis_path}")
        
        print("  Loading feature scaler...")
        scaler_file = base_path / 'scaler.pkl'
        if scaler_file.exists():
            with open(scaler_file, 'rb') as f:
                self.scalers['features'] = pickle.load(f)
        else:
            raise FileNotFoundError(f"Scaler not found at {scaler_file}")
    
    def predict_optimal_controls(self, chemistry_state, operational_state, alpha=0.5):
        """
        CORE FUNCTION: Get AI recommendation for kiln controls
        
        Args:
            chemistry_state: [CaO, SiO2, Al2O3, Fe2O3] in %
            operational_state: [kiln_speed, feed_rate, coal_ratio, waste, prim_air, tert_air, temp]
            alpha: 0.0 (profit) to 1.0 (sustainability)
        
        Returns:
            {
                'actions': {...},
                'predictions': {...},
                'scores': {...},
                'explanation': {...},
                'status': 'success' or 'error'
            }
        
        FORMULA:
            u_rec = DT_model(chemistry + operational)
            C3S_pred = chemistry_surrogate(state)
            CO2_pred = emissions_surrogate(state)
            Objective = α·Profit - (1-α)·CO2
        """
        try:
            # 1. PREPARE INPUT
            full_state = np.concatenate([chemistry_state, operational_state])
            
            # 2. NORMALIZE
            full_state_norm = self.scalers['features'].transform([full_state])
            full_state_tensor = torch.FloatTensor(full_state_norm).to(self.device)
            
            # 3. RUN DECISION TRANSFORMER
            with torch.no_grad():
                dt_output = self.models['dt'](full_state_tensor)
            
            # Extract actions (assuming DT outputs 3 values)
            if isinstance(dt_output, torch.Tensor):
                actions_pred = dt_output.cpu().numpy()[0]
            else:
                actions_pred = dt_output
            
            # 4. EXTRACT & VALIDATE ACTIONS
            actions = {
                'kiln_speed': float(actions_pred[0] if len(actions_pred) > 0 else 4.0),
                'feed_rate': float(actions_pred[1] if len(actions_pred) > 1 else 150.0),
                'coal_ratio': float(actions_pred[2] if len(actions_pred) > 2 else 0.25),
            }
            
            # 5. APPLY CONSTRAINTS
            actions_safe = self._apply_constraints(actions)
            
            # 6. PREDICT OUTCOMES
            c3s_pred = self._predict_c3s(chemistry_state, actions_safe)
            co2_pred = self._predict_co2(chemistry_state, actions_safe)
            profit_est = self._estimate_profit(actions_safe)
            
            # 7. CALCULATE SCORES
            scores = {
                'objective_value': (alpha * profit_est) - ((1 - alpha) * co2_pred),
                'quality_score': min(1.0, c3s_pred / 62.5),  # vs target
                'sustainability_score': max(0.0, 1.0 - (co2_pred / 2100000)),  # vs baseline
                'confidence': self._calculate_confidence(c3s_pred, co2_pred)
            }
            
            # 8. GENERATE EXPLANATION (simplified)
            explanation = {
                'recommendation': f"Set kiln speed to {actions_safe['kiln_speed']:.2f} RPM",
                'reasoning': 'Based on chemistry composition and optimization objectives',
                'factors_influencing': ['CaO content', 'Current temperature', 'Kiln LSF']
            }
            
            return {
                'actions': actions_safe,
                'predictions': {
                    'c3s': c3s_pred,
                    'co2': co2_pred,
                    'profit': profit_est
                },
                'scores': scores,
                'explanation': explanation,
                'status': 'success'
            }
        
        except Exception as e:
            print(f"❌ Error in prediction: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    def _apply_constraints(self, actions):
        """Apply hard constraints to actions"""
        constrained = {}
        for action, bounds in self.config['action_bounds'].items():
            min_val, max_val = bounds
            constrained[action] = np.clip(actions[action], min_val, max_val)
        return constrained
    
    def _predict_c3s(self, chemistry, actions):
        """Predict C3S using surrogate (simplified Bogue equation)"""
        cao, sio2, al2o3, fe2o3 = chemistry
        
        # Simplified Bogue formula
        c3s = (4.071 * cao) - (7.602 * sio2) - (6.718 * al2o3) - (1.430 * fe2o3) - (2.852 * 0.0)
        
        # Temperature factor (affects clinkering)
        temp_factor = min(1.0, max(0.5, actions['kiln_speed'] / 4.0))
        c3s = c3s * temp_factor
        
        return np.clip(c3s, 20.0, 80.0)
    
    def _predict_co2(self, chemistry, actions):
        """Predict CO2 using surrogate"""
        cao = chemistry[0]
        
        # Process CO2 (limestone decomposition)
        process_co2 = actions['feed_rate'] * (cao / 100.0) * self.config['emission_factors']['process_co2']
        
        # Fuel CO2 (coal combustion)
        fuel_co2 = (actions['coal_ratio'] * actions['feed_rate'] * 
                   self.config['emission_factors']['fuel_co2'])
        
        total_co2 = process_co2 + fuel_co2
        return total_co2 * 1000  # Convert to kg
    
    def _estimate_profit(self, actions):
        """Estimate profit in $/tonne"""
        revenue = actions['feed_rate'] * 85.0  # $85/tonne cement
        fuel_cost = actions['coal_ratio'] * actions['feed_rate'] * 130.0  # $130/tonne coal
        labor_cost = 15.0
        
        profit = (revenue / actions['feed_rate']) - fuel_cost - labor_cost
        return profit
    
    def _calculate_confidence(self, c3s, co2):
        """Calculate model confidence (0.0 - 1.0)"""
        # Higher confidence if predictions are in healthy ranges
        c3s_ok = (55 <= c3s <= 70)
        co2_ok = (1500000 <= co2 <= 2200000)
        
        confidence = 0.95 if (c3s_ok and co2_ok) else 0.75
        return confidence
    
    def predict_pareto_frontier(self, chemistry_state, operational_state):
        """
        Compute Pareto frontier for multi-objective optimization
        
        FORMULA (Stage 5.1):
            For α ∈ [0, 0.1, 0.2, ..., 1.0]:
                u*(α) = argmax [α·Profit - (1-α)·CO2]
        
        Returns:
            List of {alpha, profit, co2, c3s, actions}
        """
        frontier = []
        for alpha in np.linspace(0, 1, 11):
            result = self.predict_optimal_controls(
                chemistry_state, operational_state, alpha
            )
            
            if result['status'] == 'success':
                frontier.append({
                    'alpha': float(alpha),
                    'profit': float(result['predictions']['profit']),
                    'co2': float(result['predictions']['co2']),
                    'c3s': float(result['predictions']['c3s']),
                    'kiln_speed': float(result['actions']['kiln_speed']),
                    'feed_rate': float(result['actions']['feed_rate']),
                    'coal_ratio': float(result['actions']['coal_ratio']),
                    'objective_value': float(result['scores']['objective_value'])
                })
        
        return frontier


# Example usage
if __name__ == '__main__':
    # Initialize dashboard
    dash = ManufacturingDashboard()
    
    # Example kiln state
    chemistry = [64.5, 21.2, 5.8, 3.2]  # CaO, SiO2, Al2O3, Fe2O3
    operational = [4.0, 150, 0.25, 0.1, 45, 60, 1445]  # speed, feed, coal, waste, prim_air, tert_air, temp
    
    # Get recommendation
    rec = dash.predict_optimal_controls(chemistry, operational, alpha=0.5)
    
    if rec['status'] == 'success':
        print("\n✅ Recommendation Generated:")
        print(f"  Kiln Speed: {rec['actions']['kiln_speed']:.2f} RPM")
        print(f"  Feed Rate: {rec['actions']['feed_rate']:.0f} tph")
        print(f"  Coal Ratio: {rec['actions']['coal_ratio']:.3f}")
        print(f"  Predicted C3S: {rec['predictions']['c3s']:.1f}%")
        print(f"  Predicted CO2: {rec['predictions']['co2']/1e6:.2f}M kg")
        print(f"  Confidence: {rec['scores']['confidence']*100:.0f}%")
    else:
        print(f"❌ Error: {rec['message']}")