# ============================================================================
# DASHBOARD.PY - THE REAL FIX - SKIP LAYER [2]!
# ============================================================================
# Saved model has: [0], [1], [3] - NO [2]!

import sys
import os
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import torch
import numpy as np
import pandas as pd
import json
import pickle
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# CONSTANTS
# ============================================================================

DT_EMBED_DIM = 128
DT_NUM_LAYERS = 4
DT_NUM_HEADS = 4
DT_DROPOUT = 0.1
DT_OUTPUT_DIM = 13

# ============================================================================
# CORRECT DECISION TRANSFORMER - SKIPS LAYER [2]!
# ============================================================================

class DecisionTransformer(torch.nn.Module):
    """
    THE REAL SAVED STRUCTURE:
    
    policy_head: [0], [1], [3]  (NO [2]!)
    value_head: [0], [1], [3]   (NO [2]!)
    """
    
    def __init__(self, input_dim, hidden_dim=128, output_dim=13, 
                 num_layers=4, num_heads=4, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Input projection
        self.input_projection = torch.nn.Linear(input_dim, hidden_dim)
        
        # Transformer encoder
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = torch.nn.TransformerEncoder(
            encoder_layer, num_layers
        )
        
        # ✅ POLICY HEAD - [0], [1], [3] only (NO [2]!)
        # This is the ACTUAL structure in the saved model
        self.policy_head = torch.nn.ModuleDict({
            '0': torch.nn.Linear(hidden_dim, 64),      # [0]
            '1': torch.nn.ReLU(),                       # [1]
            '3': torch.nn.Linear(64, output_dim)        # [3] (skip [2]!)
        })
        
        # ✅ VALUE HEAD - [0], [1], [3] only (NO [2]!)
        self.value_head = torch.nn.ModuleDict({
            '0': torch.nn.Linear(hidden_dim, 64),      # [0]
            '1': torch.nn.ReLU(),                       # [1]
            '3': torch.nn.Linear(64, 1)                 # [3] (skip [2]!)
        })
    
    def forward(self, x):
        # x: [batch, input_dim=13]
        
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [batch, 1, 13]
        
        x = x.float()
        
        # Project
        x = self.input_projection(x)  # [batch, 1, 128]
        
        # Transformer
        x = self.transformer_encoder(x)  # [batch, 1, 128]
        
        # Last token
        x = x[:, -1, :]  # [batch, 128]
        
        # Policy head: [0] -> [1] -> [3]
        x_policy = self.policy_head['0'](x)  # [batch, 64]
        x_policy = self.policy_head['1'](x_policy)  # [batch, 64]
        policy_output = self.policy_head['3'](x_policy)  # [batch, 13]
        
        return policy_output


# ============================================================================
# MANUFACTURING DASHBOARD
# ============================================================================

class ManufacturingDashboard:
    """Manufacturing system backend"""
    
    def __init__(self, config_path=None):
        self.device = torch.device('cpu')
        self.models = {}
        self.scalers = {}
        self.features = None
        self.config = self._get_default_config()
        
        print("🔄 Initializing Manufacturing Dashboard...")
        try:
            self._load_all_models()
            print("✅ Dashboard initialized successfully!")
        except Exception as e:
            print(f"❌ Initialization error: {str(e)}")
            raise
    
    def _get_default_config(self):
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
                'process_co2': 0.507,
                'fuel_co2': 2.42,
                'electricity_co2': 0.65
            }
        }
    
    def _find_model_path(self, relative_path):
        possible_paths = [
            Path(relative_path),
            Path(__file__).parent.parent / relative_path,
            Path("D:") / relative_path if Path("D:").exists() else None,
            Path(sys.argv[0]).parent / relative_path,
        ]
        
        for path in possible_paths:
            if path and path.exists():
                print(f"  ✅ Found at: {path}")
                return path
        
        return possible_paths[0]
    
    def _load_all_models(self):
        base_path = self._find_model_path('data/trajectories')
        models_path = self._find_model_path('models/decision_transformer')
        
        # Load features
        print("  Loading feature names...")
        features_file = base_path / 'features.pkl'
        
        if features_file.exists():
            try:
                with open(features_file, 'rb') as f:
                    self.features = pickle.load(f)
                print(f"  ✅ Loaded {len(self.features)} features")
            except Exception as e:
                print(f"  ⚠️  Could not load features: {e}")
                self._use_default_features()
        else:
            self._use_default_features()
        
        # Load scaler
        print("  Loading feature scaler...")
        scaler_file = base_path / 'scaler.pkl'
        
        if scaler_file.exists():
            try:
                with open(scaler_file, 'rb') as f:
                    self.scalers['features'] = pickle.load(f)
                print("  ✅ Scaler loaded")
            except Exception as e:
                print(f"  ❌ Error: {e}")
                raise
        else:
            raise FileNotFoundError(f"Scaler not found")
        
        # Load Decision Transformer
        print("  Loading Decision Transformer model...")
        dt_path = models_path / 'policy_model.pth'
        
        if dt_path.exists():
            try:
                checkpoint = torch.load(dt_path, map_location=self.device)
                
                input_dim = len(self.features) if self.features else 13
                
                print(f"  Creating DT model:")
                print(f"    - input_dim: {input_dim}")
                print(f"    - hidden_dim: {DT_EMBED_DIM}")
                print(f"    - output_dim: {DT_OUTPUT_DIM}")
                print(f"    - num_heads: {DT_NUM_HEADS}")
                
                self.models['dt'] = DecisionTransformer(
                    input_dim=input_dim,
                    hidden_dim=DT_EMBED_DIM,
                    output_dim=DT_OUTPUT_DIM,
                    num_layers=DT_NUM_LAYERS,
                    num_heads=DT_NUM_HEADS,
                    dropout=DT_DROPOUT
                )
                
                # Load weights
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    print("  Loading model_state_dict...")
                    self.models['dt'].load_state_dict(checkpoint['model_state_dict'])
                elif isinstance(checkpoint, dict):
                    print("  Loading state dict...")
                    self.models['dt'].load_state_dict(checkpoint)
                else:
                    print("  Using checkpoint as model...")
                    self.models['dt'] = checkpoint
                
                self.models['dt'].to(self.device)
                self.models['dt'].eval()
                print("  ✅ Decision Transformer loaded!")
                
            except Exception as e:
                print(f"  ❌ Error: {e}")
                import traceback
                traceback.print_exc()
                raise
        else:
            raise FileNotFoundError(f"Model not found at {dt_path}")
        
        # Load chemistry surrogate
        print("  Loading chemistry surrogate...")
        chem_path = base_path / 'model_chemistry.json'
        if chem_path.exists():
            try:
                with open(chem_path) as f:
                    self.models['chemistry'] = json.load(f)
                print("  ✅ Chemistry loaded")
            except:
                self.models['chemistry'] = None
        else:
            self.models['chemistry'] = None
        
        # Load emissions surrogate
        print("  Loading emissions surrogate...")
        emis_path = base_path / 'model_emissions.json'
        if emis_path.exists():
            try:
                with open(emis_path) as f:
                    self.models['emissions'] = json.load(f)
                print("  ✅ Emissions loaded")
            except:
                self.models['emissions'] = None
        else:
            self.models['emissions'] = None
    
    def _use_default_features(self):
        self.features = [
            'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'LSF', 'SM', 'AM', 
            'lagged_LSF', 'kiln_speed', 'feed_rate', 'coal_ratio',
            'waste_ratio', 'kiln_temp'
        ]
        print(f"  ⚠️  Using default {len(self.features)} features")
    
    def predict_optimal_controls(self, chemistry_state, operational_state, alpha=0.5):
        try:
            # Prepare
            full_state = np.concatenate([chemistry_state, operational_state])
            
            # Normalize
            full_state_norm = self.scalers['features'].transform([full_state])
            full_state_tensor = torch.FloatTensor(full_state_norm).to(self.device)
            
            # Run model
            with torch.no_grad():
                dt_output = self.models['dt'](full_state_tensor)
            
            # Extract all 13 outputs
            output_all = dt_output.cpu().numpy()[0]
            
            # Take first 3 as actions
            actions_pred = output_all[:3]
            
            actions = {
                'kiln_speed': float(actions_pred[0] if len(actions_pred) > 0 else 4.0),
                'feed_rate': float(actions_pred[1] if len(actions_pred) > 1 else 150.0),
                'coal_ratio': float(actions_pred[2] if len(actions_pred) > 2 else 0.25),
            }
            
            # Constraints
            actions_safe = self._apply_constraints(actions)
            
            # Predictions
            c3s_pred = self._predict_c3s(chemistry_state, actions_safe)
            co2_pred = self._predict_co2(chemistry_state, actions_safe)
            profit_est = self._estimate_profit(actions_safe)
            
            # Scores
            scores = {
                'objective_value': (alpha * profit_est) - ((1 - alpha) * co2_pred),
                'quality_score': min(1.0, c3s_pred / 62.5),
                'sustainability_score': max(0.0, 1.0 - (co2_pred / 2100000)),
                'confidence': self._calculate_confidence(c3s_pred, co2_pred)
            }
            
            explanation = {
                'recommendation': f"Set kiln speed to {actions_safe['kiln_speed']:.2f} RPM",
                'reasoning': 'Based on chemistry and optimization objectives',
                'factors_influencing': ['CaO content', 'Temperature', 'LSF']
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
            print(f"❌ Error: {str(e)}")
            return {'status': 'error', 'message': str(e)}
    
    def _apply_constraints(self, actions):
        constrained = {}
        for action, bounds in self.config['action_bounds'].items():
            if action in actions:
                constrained[action] = np.clip(actions[action], bounds[0], bounds[1])
        return constrained
    
    def _predict_c3s(self, chemistry, actions):
        cao = chemistry[0]
        c3s = (4.071 * cao) - (7.602 * chemistry[1]) - (6.718 * chemistry[2]) - (1.430 * chemistry[3])
        temp_factor = min(1.0, max(0.5, actions['kiln_speed'] / 4.0))
        c3s = c3s * temp_factor
        return np.clip(c3s, 20.0, 80.0)
    
    def _predict_co2(self, chemistry, actions):
        cao = chemistry[0]
        process_co2 = actions['feed_rate'] * (cao / 100.0) * 0.507
        fuel_co2 = actions['coal_ratio'] * actions['feed_rate'] * 2.42
        return (process_co2 + fuel_co2) * 1000
    
    def _estimate_profit(self, actions):
        revenue = actions['feed_rate'] * 85.0
        fuel_cost = actions['coal_ratio'] * actions['feed_rate'] * 130.0
        return (revenue / actions['feed_rate']) - fuel_cost - 15.0
    
    def _calculate_confidence(self, c3s, co2):
        c3s_ok = (55 <= c3s <= 70)
        co2_ok = (1500000 <= co2 <= 2200000)
        return 0.95 if (c3s_ok and co2_ok) else 0.75
    
    def predict_pareto_frontier(self, chemistry_state, operational_state):
        frontier = []
        for alpha in np.linspace(0, 1, 11):
            result = self.predict_optimal_controls(chemistry_state, operational_state, alpha)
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


# ============================================================================
# TEST
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*70)
    print("MANUFACTURING DASHBOARD - TEST")
    print("="*70 + "\n")
    
    try:
        dash = ManufacturingDashboard()
    except Exception as e:
        print(f"\n❌ Failed: {e}")
        exit(1)
    
    # Full 13 features in order:
    # [CaO, SiO2, Al2O3, Fe2O3, LSF, SM, AM, lagged_LSF, kiln_speed, feed_rate, coal_ratio, waste_ratio, kiln_temp]
    chemistry = [64.5, 21.2, 5.8, 3.2, 0.98, 2.5, 2.4, 0.97]  # 8 features
    operational = [4.0, 150, 0.25, 0.1, 1445]  # 5 features
    # Total: 13 ✅
    
    print("\n📊 Testing prediction...")
    rec = dash.predict_optimal_controls(chemistry, operational, alpha=0.5)
    
    if rec['status'] == 'success':
        print("\n✅ Recommendation Generated:")
        print(f"  Kiln Speed: {rec['actions']['kiln_speed']:.2f} RPM")
        print(f"  Feed Rate: {rec['actions']['feed_rate']:.0f} tph")
        print(f"  Coal Ratio: {rec['actions']['coal_ratio']:.3f}")
        print(f"  Predicted C3S: {rec['predictions']['c3s']:.1f}%")
        print(f"  Predicted CO2: {rec['predictions']['co2']/1e6:.2f}M kg")
        print(f"  Estimated Profit: ${rec['predictions']['profit']:.2f}/tonne")
        print(f"  Confidence: {rec['scores']['confidence']*100:.0f}%")
    else:
        print(f"\n❌ Error: {rec['message']}")
    
    print("\n📊 Computing Pareto frontier...")
    pareto = dash.predict_pareto_frontier(chemistry, operational)
    print(f"  ✅ Computed {len(pareto)} frontier points")
    
    print("\n" + "="*70)
    print("✅ Dashboard test complete!")
    print("="*70 + "\n")
