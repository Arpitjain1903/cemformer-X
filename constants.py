"""
================================================================================
constants.py - UNIFIED CONSTANTS FOR OPC OPTIMIZATION
================================================================================
Purpose:
  Centralized configuration for all phases (1.2-4).
  Houses chemistry bounds, operational limits, cost factors, and ML hyperparameters.

Organization:
  1. Chemistry Moduli & Phases (Bogue's equations)
  2. Operational Constraints (Equipment bounds)
  3. Thermal Dynamics (Kiln physics)
  4. Emission Factors (CO2 calculations)
  5. Economic Parameters (Costs & pricing)
  6. Decision Transformer Hyperparameters
  7. Validation & Performance Targets
  8. Utility Functions

Reference: Roadmap Phases 1.2-2
Author: OPC Optimization Team
================================================================================
"""

import numpy as np
from typing import Dict, Tuple

# ============================================================================
# SECTION 1: CHEMICAL MODULI & PHASES (CEMENT CHEMISTRY)
# ============================================================================
# Based on Bogue equations and cement chemistry standards

LSF_MIN, LSF_MAX = 0.92, 0.96          # Lime Saturation Factor [IS-4032]
SM_MIN, SM_MAX = 2.3, 2.7              # Silica Modulus [IS-4032]
AM_MIN, AM_MAX = 1.3, 1.6              # Alumina Modulus [IS-4032]

# Raw material composition bounds (wt%)
CAO_MIN, CAO_MAX = 62.0, 67.0          # Calcium Oxide
SIO2_MIN, SIO2_MAX = 19.0, 24.0        # Silicon Dioxide
AL2O3_MIN, AL2O3_MAX = 4.5, 7.5        # Aluminum Oxide
FE2O3_MIN, FE2O3_MAX = 2.5, 4.5        # Iron Oxide

# Clinker phase bounds (wt%)
C3S_MIN, C3S_MAX = 55.0, 75.0          # Alite (early strength)
C2S_MIN, C2S_MAX = 8.0, 20.0           # Belite (late strength)

# ============================================================================
# SECTION 2: OPERATIONAL CONSTRAINTS (KILN CONTROLS)
# ============================================================================
# Equipment-level bounds from industrial standards

KILN_SPEED_MIN, KILN_SPEED_MAX = 2.0, 5.0                      # RPM
FEED_RATE_MIN, FEED_RATE_MAX = 50.0, 200.0                    # tonnes/hour
COAL_RATIO_MIN, COAL_RATIO_MAX = 0.05, 0.35                   # Fuel fraction
WASTE_RATIO_MIN, WASTE_RATIO_MAX = 0.0, 0.15                  # Waste heat fraction
PRIMARY_AIR_FLOW_MIN, PRIMARY_AIR_FLOW_MAX = 100.0, 300.0      # m³/min
TERTIARY_AIR_FLOW_MIN, TERTIARY_AIR_FLOW_MAX = 50.0, 150.0    # m³/min

# ============================================================================
# SECTION 3: THERMAL DYNAMICS (KILN PHYSICS)
# ============================================================================
# Captures thermal characteristics of rotary kiln

KILN_TEMP_MIN = 1400.0                 # Minimum for clinkering
KILN_TEMP_MAX = 1500.0                 # Maximum (lining protection)
KILN_TEMP_SETPOINT = 1450.0            # Ideal operating point

KILN_THERMAL_LAG_MINUTES = 30          # System response time (~30 min)
KILN_HEAT_CAPACITY_MJ_C = 5000         # Heat capacity (MJ/°C)
KILN_CAPACITY_TPH = 150.0              # Maximum throughput (tonnes/hour)

# ============================================================================
# SECTION 4: EMISSION FACTORS (INDIA 2026 STANDARDS)
# ============================================================================
# CO2 equivalents for process and energy

EF_COAL = 2.42                         # kg CO2 / kg coal
EF_PETCOKE = 2.55                      # kg CO2 / kg petcoke
EF_PROCESS = 0.507                     # kg CO2 / kg clinker (CaCO3 decomposition)
EF_ELECTRICITY = 0.65                  # kg CO2 / kWh (India grid 2026)

# ============================================================================
# SECTION 5: ECONOMIC PARAMETERS (COSTS & PRICING)
# ============================================================================
# Material costs, fuel prices, carbon pricing

# Raw material costs ($/tonne)
PRICE_LIMESTONE_USD_TON = 8.0
PRICE_CLAY_USD_TON = 12.0
PRICE_GYPSUM_USD_TON = 15.0
PRICE_SLAG_USD_TON = 25.0
PRICE_FLYASH_USD_TON = 20.0

# Fuel and energy costs
PRICE_COAL_USD_TON = 55.0
PRICE_PETCOKE_USD_TON = 65.0
PRICE_ELECTRICITY_USD_KWH = 0.08

# Carbon pricing (voluntary markets / carbon tax)
PRICE_CARBON_USD_TONNE_CO2 = 12.0

# Transport costs
ROAD_COST_USD_TON_KM = 0.05
RAIL_COST_USD_TON_KM = 0.03

# ============================================================================
# SECTION 6: REWARD FUNCTION CONFIGURATION
# ============================================================================
# Multi-objective optimization weighting

QUALITY_THRESHOLD = 62.0               # Minimum acceptable C3S%
PENALTY_MULTIPLIER = 5.0               # Multiplier for quality violations
PENALTY_COST_MULTIPLIER = 2.0          # Multiplier for cost violations

# Alpha parameter (objective weighting)
ALPHA_MIN = 0.0                        # Cost-optimized (0 = minimize cost)
ALPHA_MAX = 1.0                        # CO2-optimized (1 = minimize CO2)
ALPHA_EXPLORATION_RANGE = [0.2, 0.4, 0.6, 0.8]  # For Pareto analysis

# ============================================================================
# SECTION 7: PRODUCTION & INVENTORY CONSTRAINTS
# ============================================================================
# Factory-level constraints

CLINKER_INVENTORY_MIN_TON = 500.0
CLINKER_INVENTORY_MAX_TON = 5000.0
CEMENT_INVENTORY_MIN_TON = 1000.0
CEMENT_INVENTORY_MAX_TON = 10000.0

CEMENT_DEMAND_MIN_TON_DAY = 1500.0
CEMENT_DEMAND_MAX_TON_DAY = 4000.0

# ============================================================================
# SECTION 8: EFFICIENCY TARGETS (PHYSICS VALIDATOR)
# ============================================================================
# Baseline targets for exergy, thermal efficiency, circularity

EXERGY_EFFICIENCY_MIN_PCT = 40.0
EXERGY_EFFICIENCY_TARGET_PCT = 55.0

THERMAL_EFFICIENCY_MIN_PCT = 65.0
THERMAL_EFFICIENCY_TARGET_PCT = 75.0

CIRCULARITY_INDEX_MIN = 0.1
CIRCULARITY_INDEX_TARGET = 0.25

# ============================================================================
# SECTION 9: SURROGATE MODEL PARAMETERS (PHASE 1.3)
# ============================================================================
# XGBoost training and performance targets

SURROGATE_INFERENCE_TIME_MS = 10.0     # Target inference time

SURROGATE_ACCURACY_RMSE_THRESHOLD = {
    'C3S': 2.0,                        # ±2% acceptable error on Alite
    'CO2': 5.0,                        # ±5 kg acceptable error on CO2
    'cost': 0.5,                       # ±$0.50/tonne acceptable error
}

# ============================================================================
# SECTION 10: DECISION TRANSFORMER HYPERPARAMETERS (PHASE 2)
# ============================================================================
# Architecture and training settings

# Architecture
DT_MAX_CONTEXT_LENGTH = 128            # Number of past timesteps in context
DT_EMBED_DIM = 256                     # Embedding dimension
DT_NUM_HEADS = 8                       # Attention heads
DT_NUM_LAYERS = 4                      # Transformer decoder layers
DT_DROPOUT = 0.1                       # Dropout rate
DT_TIMESTEP_EMBED_DIM = 64             # Separate timestep embedding dimension
DT_MAX_TIMESTEPS = 1000                # Maximum position encoding

# Training
DT_LEARNING_RATE = 1e-4                # Initial learning rate
DT_BATCH_SIZE = 32                     # Training batch size
DT_EPOCHS = 100                        # Maximum epochs
DT_EARLY_STOPPING_PATIENCE = 20        # Early stopping patience
DT_WEIGHT_ACTION = 1.0                 # Action prediction weight
DT_WEIGHT_CHEMISTRY = 0.5              # Chemistry prediction weight
DT_WEIGHT_EMISSIONS = 0.5              # Emissions prediction weight
DT_WEIGHT_VALUE = 0.1                  # Value prediction weight

# ============================================================================
# SECTION 11: DATA & SIMULATION PARAMETERS
# ============================================================================
# Trajectory generation and ML pipeline

TRAJECTORY_LENGTH = 2500               # Number of expert episodes
TIMESTEP_DURATION_MINUTES = 1          # Each step = 1 minute

# Data split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ============================================================================
# SECTION 12: UTILITY FUNCTIONS
# ============================================================================

def get_constraint_bounds() -> Dict[str, Tuple[float, float]]:
    """
    Returns dictionary of all constraint bounds.
    
    Used by physics_validator.py and optimization code.
    
    Returns:
        dict: {'constraint_name': (min, max), ...}
    """
    return {
        # Chemistry moduli
        'LSF': (LSF_MIN, LSF_MAX),
        'SM': (SM_MIN, SM_MAX),
        'AM': (AM_MIN, AM_MAX),
        
        # Raw material composition
        'CaO': (CAO_MIN, CAO_MAX),
        'SiO2': (SIO2_MIN, SIO2_MAX),
        'Al2O3': (AL2O3_MIN, AL2O3_MAX),
        'Fe2O3': (FE2O3_MIN, FE2O3_MAX),
        
        # Clinker phases
        'C3S': (C3S_MIN, C3S_MAX),
        'C2S': (C2S_MIN, C2S_MAX),
        
        # Operational
        'kiln_temp': (KILN_TEMP_MIN, KILN_TEMP_MAX),
        'kiln_speed': (KILN_SPEED_MIN, KILN_SPEED_MAX),
        'feed_rate': (FEED_RATE_MIN, FEED_RATE_MAX),
        'coal_ratio': (COAL_RATIO_MIN, COAL_RATIO_MAX),
        'waste_ratio': (WASTE_RATIO_MIN, WASTE_RATIO_MAX),
        'primary_air_flow': (PRIMARY_AIR_FLOW_MIN, PRIMARY_AIR_FLOW_MAX),
        'tertiary_air_flow': (TERTIARY_AIR_FLOW_MIN, TERTIARY_AIR_FLOW_MAX),
    }


def validate_constraint(name: str, value: float) -> bool:
    """
    Quick validation helper. Returns True if value is within bounds.
    
    Args:
        name: Constraint name (e.g., 'C3S', 'kiln_temp')
        value: Value to validate
    
    Returns:
        bool: True if in bounds, False otherwise
    
    Example:
        if not validate_constraint('C3S', predicted_c3s):
            print(f"C3S {predicted_c3s}% violates bounds")
    """
    bounds = get_constraint_bounds()
    
    if name not in bounds:
        return False
    
    min_val, max_val = bounds[name]
    return min_val <= value <= max_val


def clamp_to_bounds(name: str, value: float) -> float:
    """
    Clamp value to constraint bounds (hard constraint enforcement).
    
    Args:
        name: Constraint name
        value: Value to clamp
    
    Returns:
        float: Value clamped to valid range
    """
    bounds = get_constraint_bounds()
    
    if name not in bounds:
        return value
    
    min_val, max_val = bounds[name]
    return np.clip(value, min_val, max_val)


# ============================================================================
# VERSION & METADATA
# ============================================================================

__version__ = "2.0"
__author__ = "OPC Optimization Team"
__last_updated__ = "2026-02-16"

"""
CHANGELOG:
v2.0 - Added ALPHA_MIN/MAX, PENALTY_MULTIPLIER, all missing DT/surrogate params
v1.0 - Initial constants from Phase 1.1

TUNING NOTES:
1. Thermal lag (30 min): Verify with factory data; adjust if needed
2. Carbon price: Update quarterly as policy changes
3. DT hyperparams: Tune max_depth, learning_rate if convergence issues
4. Context length: 128 timesteps = ~2 hours; adjust for slower factory
5. Inference targets: Verify <10ms surrogates and <100ms DT on your hardware
"""