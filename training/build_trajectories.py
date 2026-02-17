"""
build_trajectories_final.py - Production-Ready Expert Trajectory Generator for OPC Optimization
Phase 1.2: Generate 2,500 expert episodes using Bogue's Equations (Physics-Based, No Optimization Calls)

Key Features:
- Bogue's equations for clinker phase prediction (C3S, C2S)
- Chemistry moduli calculation (LSF, SM, AM)
- CO2 emissions from process + fuel + electricity (using IPCC Tier 1 methodology)
- Multi-objective reward function with α-parameter
- Physics-informed sampling within realistic bounds
- Train/Val/Test split (70/15/15)
- Full validation and statistics reporting

Author: Ashutosh Tiwari (Fixed Version)
Date: 2026-02-17
"""

import pandas as pd
import numpy as np
import yaml
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

# ============================================================================
# SECTION 1: CONFIGURATION & CONSTANTS
# ============================================================================

class Config:
    """Central configuration for trajectory generation."""
    
    # Data generation
    NUM_TRAJECTORIES = 2500
    TRAJECTORY_LENGTH = 1  # 1 step per trajectory (2500 independent samples)
    TOTAL_TIMESTEPS = NUM_TRAJECTORIES * TRAJECTORY_LENGTH
    
    # Raw material composition bounds (wt.%)
    CAO_RANGE = (62.0, 66.0)
    SIO2_RANGE = (19.5, 23.0)
    AL2O3_RANGE = (4.5, 6.5)
    FE2O3_RANGE = (2.5, 4.0)
    
    # Chemistry moduli target ranges
    LSF_RANGE = (0.95, 1.05)
    SM_RANGE = (2.3, 2.8)
    AM_RANGE = (1.5, 3.0)
    
    # Clinker phase targets (wt.%)
    C3S_MIN = 35.0
    C3S_MAX = 75.0
    C3S_TARGET = 60.0  # Quality threshold
    C2S_MIN = 5.0
    C2S_MAX = 40.0
    
    # Operational parameters
    KILN_SPEED_RANGE = (2.0, 4.0)  # RPM
    FEED_RATE_RANGE = (150, 250)   # tonnes/hour
    COAL_RATIO_RANGE = (0.6, 0.9)  # fraction
    WASTE_RATIO_RANGE = (0.0, 0.2) # fraction
    PRIMARY_AIR_RANGE = (40, 50)    # m³/min
    TERTIARY_AIR_RANGE = (55, 65)   # m³/min
    KILN_TEMP_RANGE = (1400, 1500)  # °C
    KILN_TEMP_SETPOINT = 1450        # °C
    
    # Cost parameters (USD/unit)
    PRICE_LIMESTONE_USD_TON = 8.5
    PRICE_COAL_USD_TON = 65.0
    PRICE_ELECTRICITY_USD_KWH = 0.08
    
    # Multi-objective optimization
    ALPHA_RANGE = (0.0, 1.0)  # 0 = cost-optimized, 1 = CO2-optimized
    
    # Output
    OUTPUT_DIR = r'D:\arpit\cemformer\data\trajectories'
    EMISSION_FACTORS_FILE = r'D:\arpit\cemformer\data\emission_factors.yaml'
    
    # Random seed for reproducibility
    RANDOM_SEED = 42


# ============================================================================
# SECTION 2: EMISSION FACTORS & CONSTANTS
# ============================================================================

class EmissionFactors:
    """Load emission factors from YAML."""
    
    def __init__(self, yaml_path):
        self.yaml_path = yaml_path
        self.data = self._load_yaml()
        self._set_constants()
    
    def _load_yaml(self):
        """Load emission factors from YAML file."""
        try:
            with open(self.yaml_path, 'r') as f:
                data = yaml.safe_load(f)
                print(f"✓ Loaded emission factors from {self.yaml_path}")
                return data
        except FileNotFoundError:
            print(f"⚠ Warning: {self.yaml_path} not found. Using defaults.")
            return self._defaults()
    
    def _defaults(self):
        """Default emission factors (IPCC Tier 1)."""
        return {
            'kiln_process': {
                'clinker_factor': 0.507,
                'process_calcination': 0.63,
                'coal_emission_rate': 2.42
            },
            'electricity_grid': {
                'india_grid_ef': 0.82
            }
        }
    
    def _set_constants(self):
        """Extract constants."""
        kiln = self.data.get('kiln_process', {})
        elec = self.data.get('electricity_grid', {})
        
        self.EF_PROCESS = kiln.get('clinker_factor', 0.507)  # kg CO2/kg clinker
        self.EF_COAL = kiln.get('coal_emission_rate', 2.42)  # tCO2/tonne coal
        self.EF_ELECTRICITY = elec.get('india_grid_ef', 0.82)  # kg CO2/kWh
    
    def __repr__(self):
        return f"EmissionFactors(process={self.EF_PROCESS}, coal={self.EF_COAL}, elec={self.EF_ELECTRICITY})"


# ============================================================================
# SECTION 3: BOGUE'S EQUATIONS & CHEMISTRY MODULI
# ============================================================================

def calculate_bogue_phases(CaO, SiO2, Al2O3, Fe2O3, SO3=3.0):
  
    C3S = 4.071*CaO - 7.602*SiO2 - 6.718*Al2O3 - 1.430*Fe2O3 - 2.852*SO3
    C2S = 2.867*SiO2 - 0.7544*C3S
    C3A = 2.650*Al2O3 - 1.692*Fe2O3
    C4AF = 3.043*Fe2O3
    
    return max(0, C3S), max(0, C2S), max(0, C3A), max(0, C4AF)


def calculate_lime_saturation_factor(CaO, SiO2, Al2O3, Fe2O3):
    
    denom = 2.8*SiO2 + 1.1*Al2O3 + 0.7*Fe2O3
    return CaO / denom if denom > 1e-6 else 0.0


def calculate_silica_modulus(SiO2, Al2O3, Fe2O3):
 
    denom = Al2O3 + Fe2O3
    return SiO2 / denom if denom > 1e-6 else 0.0


def calculate_alumina_modulus(Al2O3, Fe2O3):
   
    return Al2O3 / Fe2O3 if Fe2O3 > 1e-6 else 0.0


# ============================================================================
# SECTION 4: CO2 EMISSIONS & EFFICIENCY METRICS
# ============================================================================

def calculate_co2_emissions(coal_ratio, waste_ratio, feed_rate, C3S_pct, EF, kiln_temp=1450):
   
    petcoke_ratio = max(0, 1.0 - coal_ratio - waste_ratio)
    
    # 1. Process emissions (calcination)
    process_emissions = EF.EF_PROCESS * 1000  # kg CO2/tonne clinker
    
    # 2. Fuel emissions
    thermal_mj_per_tonne = 3500  # Typical kiln thermal requirement
    coal_frac = coal_ratio / (coal_ratio + petcoke_ratio) if (coal_ratio + petcoke_ratio) > 0 else 0.5
    
    # Coal: ~4.2 MJ/kg, Petcoke: ~4.5 MJ/kg
    coal_kg_per_tonne = (coal_frac * thermal_mj_per_tonne) / 4.2
    petcoke_kg_per_tonne = ((1-coal_frac) * thermal_mj_per_tonne) / 4.5
    
    # Emission factors
    ef_coal = EF.EF_COAL  # tCO2/tonne coal → kg CO2/kg coal
    ef_petcoke = 3.0  # tCO2/tonne petcoke
    
    fuel_emissions = (coal_kg_per_tonne * ef_coal * 1000 + 
                      petcoke_kg_per_tonne * ef_petcoke * 1000)
    
    # 3. Electricity emissions
    electricity_kwh_per_tonne = 150.0  # Typical for semi-integrated plant
    electricity_emissions = electricity_kwh_per_tonne * EF.EF_ELECTRICITY
    
    return process_emissions + fuel_emissions + electricity_emissions


def calculate_exergy_efficiency(kiln_temp, feed_rate, coal_ratio):
  
    baseline = 50.0
    temp_penalty = max(0, (kiln_temp - 1450.0) * 0.02)  # 0.02% per °C above 1450°C
    feed_bonus = (feed_rate - 150.0) / (250.0 - 150.0) * 5.0  # 0-5% bonus
    coal_bonus = coal_ratio * 3.0  # 0-3% bonus
    
    exergy = baseline - temp_penalty + feed_bonus + coal_bonus
    return np.clip(exergy, 40.0, 80.0)


# ============================================================================
# SECTION 5: EXPERT TRAJECTORY BUILDER
# ============================================================================

class ExpertTrajectoryBuilder:
    """Generates realistic cement manufacturing trajectories using physics-based methods."""
    
    def __init__(self, num_trajectories=2500, config=Config, emission_factors=None):
        
        self.num_trajectories = num_trajectories
        self.config = config
        self.ef = emission_factors
        self.trajectories = []
        
        np.random.seed(config.RANDOM_SEED)
    
    def sample_raw_material_composition(self):
        """Sample raw material composition using normal distribution around targets."""
        cao_target = (self.config.CAO_RANGE[0] + self.config.CAO_RANGE[1]) / 2
        sio2_target = (self.config.SIO2_RANGE[0] + self.config.SIO2_RANGE[1]) / 2
        al2o3_target = (self.config.AL2O3_RANGE[0] + self.config.AL2O3_RANGE[1]) / 2
        fe2o3_target = (self.config.FE2O3_RANGE[0] + self.config.FE2O3_RANGE[1]) / 2
        
        cao = np.clip(np.random.normal(cao_target, 1.5), *self.config.CAO_RANGE)
        sio2 = np.clip(np.random.normal(sio2_target, 1.2), *self.config.SIO2_RANGE)
        al2o3 = np.clip(np.random.normal(al2o3_target, 0.5), *self.config.AL2O3_RANGE)
        fe2o3 = np.clip(np.random.normal(fe2o3_target, 0.4), *self.config.FE2O3_RANGE)
        
        return cao, sio2, al2o3, fe2o3
    
    def sample_operational_parameters(self):
        """Sample kiln operational parameters."""
        kiln_speed = np.random.uniform(*self.config.KILN_SPEED_RANGE)
        feed_rate = np.random.uniform(*self.config.FEED_RATE_RANGE)
        coal_ratio = np.random.uniform(*self.config.COAL_RATIO_RANGE)
        waste_ratio = np.random.uniform(0, min(self.config.WASTE_RATIO_RANGE[1], 1.0 - coal_ratio))
        primary_air = np.random.uniform(*self.config.PRIMARY_AIR_RANGE)
        tertiary_air = np.random.uniform(*self.config.TERTIARY_AIR_RANGE)
        
        return kiln_speed, feed_rate, coal_ratio, waste_ratio, primary_air, tertiary_air
    
    def sample_kiln_temperature(self):
        """Sample kiln temperature centered on setpoint."""
        kiln_temp = np.random.normal(self.config.KILN_TEMP_SETPOINT, 15.0)
        return np.clip(kiln_temp, *self.config.KILN_TEMP_RANGE)
    
    def calculate_reward(self, c3s, co2_kg, cost_usd_ton, alpha):
       
        # Quality score
        if c3s >= self.config.C3S_TARGET:
            quality_score = 1.0
        else:
            quality_score = max(0, (c3s - self.config.C3S_MIN) / 
                               (self.config.C3S_TARGET - self.config.C3S_MIN))
        
        # Cost reward (normalized to $40-$60/tonne)
        cost_normalized = np.clip((cost_usd_ton - 40.0) / 20.0, 0, 1)
        cost_reward = -(cost_normalized ** 2)
        
        # CO2 reward (normalized to 600-800 kg/tonne)
        co2_normalized = np.clip((co2_kg - 600.0) / 200.0, 0, 1)
        co2_reward = -(co2_normalized ** 2)
        
        # Composite reward
        return quality_score * ((1.0 - alpha) * cost_reward + alpha * co2_reward)
    
    def generate_trajectory(self, traj_id):
        """
        Generate a single trajectory (2500 steps for Phase 1.2).
        
        Args:
            traj_id: Trajectory ID for reproducibility
        
        Returns:
            list: List of trajectory records
        """
        trajectory = []
        alpha = np.random.uniform(*self.config.ALPHA_RANGE)
        start_time = datetime(2025, 1, 1) + timedelta(days=traj_id)
        lagged_lsf = None
        
        for step in range(self.config.TRAJECTORY_LENGTH):
            timestamp = start_time + timedelta(minutes=step)
            
            # Sample parameters
            cao, sio2, al2o3, fe2o3 = self.sample_raw_material_composition()
            kiln_speed, feed_rate, coal_ratio, waste_ratio, prim_air, tert_air = self.sample_operational_parameters()
            kiln_temp = self.sample_kiln_temperature()
            
            # Calculate chemistry
            lsf = calculate_lime_saturation_factor(cao, sio2, al2o3, fe2o3)
            sm = calculate_silica_modulus(sio2, al2o3, fe2o3)
            am = calculate_alumina_modulus(al2o3, fe2o3)
            c3s, c2s, c3a, c4af = calculate_bogue_phases(cao, sio2, al2o3, fe2o3)
            
            # Calculate emissions and efficiency
            co2_kg = calculate_co2_emissions(coal_ratio, waste_ratio, feed_rate, c3s, self.ef, kiln_temp)
            exergy_eff = calculate_exergy_efficiency(kiln_temp, feed_rate, coal_ratio)
            
            # Estimate operational cost
            cost_fuel = coal_ratio * self.config.PRICE_COAL_USD_TON * 0.08  # 8% of feed
            cost_electricity = 150.0 * self.config.PRICE_ELECTRICITY_USD_KWH
            cost_materials = self.config.PRICE_LIMESTONE_USD_TON * 0.8
            cost_usd_ton = cost_fuel + cost_electricity + cost_materials
            
            # Calculate reward
            reward = self.calculate_reward(c3s, co2_kg, cost_usd_ton, alpha)
            
            # Create record
            record = {
                'step': step,
                'timestamp': timestamp,
                'alpha': alpha,
                'CaO': cao,
                'SiO2': sio2,
                'Al2O3': al2o3,
                'Fe2O3': fe2o3,
                'LSF': lsf,
                'SM': sm,
                'AM': am,
                'lagged_LSF': lagged_lsf if lagged_lsf is not None else lsf,
                'kiln_speed': kiln_speed,
                'feed_rate': feed_rate,
                'coal_ratio': coal_ratio,
                'waste_ratio': waste_ratio,
                'primary_air_flow': prim_air,
                'tertiary_air_flow': tert_air,
                'kiln_temp': kiln_temp,
                'Alite_C3S_pct': c3s,
                'Belite_C2S_pct': c2s,
                'total_CO2_kg': co2_kg,
                'exergy_efficiency_pct': exergy_eff,
                'reward': reward,
            }
            
            trajectory.append(record)
            lagged_lsf = lsf
        
        return trajectory
    
    def generate_all_trajectories(self):
        """Generate all 2500 trajectories."""
        print(f"\n{'='*80}")
        print(f"PHASE 1.2: GENERATING {self.num_trajectories:,} EXPERT TRAJECTORIES")
        print(f"{'='*80}")
        print(f"Config: TRAJECTORY_LENGTH = {self.config.TRAJECTORY_LENGTH}")
        print(f"Total timesteps: {self.num_trajectories * self.config.TRAJECTORY_LENGTH:,}")
        
        for traj_id in range(self.num_trajectories):
            if (traj_id + 1) % 250 == 0:
                print(f"  Progress: {traj_id + 1:,} / {self.num_trajectories:,}")
            
            trajectory = self.generate_trajectory(traj_id)
            self.trajectories.extend(trajectory)
        
        print(f"✓ Generated {len(self.trajectories):,} timesteps total\n")
    
    def to_dataframe(self):
        """Convert to pandas DataFrame."""
        return pd.DataFrame(self.trajectories)
    
    # ...existing code...
    
    def save_csv(self, output_path=None):
        """Save trajectories to CSV (ensure parent directory exists)."""
        from pathlib import Path

        if output_path is None:
            output_path = self.config.OUTPUT_DIR

        p = Path(output_path)
        # if a directory path was provided, use default filename inside it
        if p.exists() and p.is_dir():
            p = p / 'factory_trajectories.csv'
        else:
            # if it looks like a directory (no suffix) treat as dir
            if p.suffix == '':
                p = p / 'factory_trajectories.csv'

        p.parent.mkdir(parents=True, exist_ok=True)

        df = self.to_dataframe()
        df.to_csv(str(p), index=False)
        print(f"✓ Saved {len(df):,} records to {p}")

        return df
# ...existing code...


# ============================================================================
# SECTION 6: VALIDATION
# ============================================================================

def validate_trajectories(df, config=Config):
    """Validate trajectories against chemistry constraints."""
    print(f"\n{'='*80}")
    print("TRAJECTORY VALIDATION REPORT")
    print(f"{'='*80}")
    
    # LSF validation
    lsf_ok = ((df['LSF'] >= config.LSF_RANGE[0]) & (df['LSF'] <= config.LSF_RANGE[1])).sum()
    lsf_pct = 100 * lsf_ok / len(df)
    status_lsf = "✓" if lsf_pct > 95 else "⚠"
    print(f"{status_lsf} LSF [{config.LSF_RANGE[0]}, {config.LSF_RANGE[1]}]: {lsf_ok}/{len(df)} ({lsf_pct:.1f}%)")
    
    # SM validation
    sm_ok = ((df['SM'] >= config.SM_RANGE[0]) & (df['SM'] <= config.SM_RANGE[1])).sum()
    sm_pct = 100 * sm_ok / len(df)
    status_sm = "✓" if sm_pct > 95 else "⚠"
    print(f"{status_sm} SM [{config.SM_RANGE[0]}, {config.SM_RANGE[1]}]: {sm_ok}/{len(df)} ({sm_pct:.1f}%)")
    
    # C3S validation
    c3s_ok = ((df['Alite_C3S_pct'] >= config.C3S_MIN) & (df['Alite_C3S_pct'] <= config.C3S_MAX)).sum()
    c3s_pct = 100 * c3s_ok / len(df)
    status_c3s = "✓" if c3s_pct > 95 else "⚠"
    print(f"{status_c3s} C3S [{config.C3S_MIN}, {config.C3S_MAX}%]: {c3s_ok}/{len(df)} ({c3s_pct:.1f}%)")
    
    # Temperature validation
    temp_ok = ((df['kiln_temp'] >= config.KILN_TEMP_RANGE[0]) & 
               (df['kiln_temp'] <= config.KILN_TEMP_RANGE[1])).sum()
    temp_pct = 100 * temp_ok / len(df)
    status_temp = "✓" if temp_pct > 99 else "⚠"
    print(f"{status_temp} Kiln Temp [{config.KILN_TEMP_RANGE[0]}, {config.KILN_TEMP_RANGE[1]}°C]: {temp_ok}/{len(df)} ({temp_pct:.1f}%)")
    
    # Statistics
    print(f"\n{'-'*80}")
    print("STATISTICS")
    print(f"{'-'*80}")
    stats_cols = ['LSF', 'SM', 'AM', 'Alite_C3S_pct', 'kiln_temp', 'total_CO2_kg', 'reward']
    for col in stats_cols:
        if col in df.columns:
            mean_val = df[col].mean()
            std_val = df[col].std()
            min_val = df[col].min()
            max_val = df[col].max()
            print(f"{col:20s}: {mean_val:8.2f} ± {std_val:6.2f} (range: {min_val:8.2f} to {max_val:8.2f})")
    
    print(f"{'='*80}\n")


# ============================================================================
# SECTION 7: TRAIN/VAL/TEST SPLIT
# ============================================================================

# ...existing code...
def split_and_save_trajectories(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15,
                                output_dir='D:\\arpit\\cemformer\\data\\trajectories', random_state=42):
    """Split into train/val/test and save."""
    
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.01, "Ratios must sum to 1.0"
    
    print(f"\n{'='*80}")
    print("TRAIN/VALIDATION/TEST SPLIT")
    print(f"{'='*80}")
    
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    df_train = df.iloc[:train_end].copy()
    df_val = df.iloc[train_end:val_end].copy()
    df_test = df.iloc[val_end:].copy()
    
    print(f"Total:       {n:,}")
    print(f"Train:       {len(df_train):,} ({100*len(df_train)/n:.1f}%)")
    print(f"Validation:  {len(df_val):,} ({100*len(df_val)/n:.1f}%)")
    print(f"Test:        {len(df_test):,} ({100*len(df_test)/n:.1f}%)")
    
    # Save files
    train_file = os.path.join(output_dir, 'factory_trajectories_train.csv')
    val_file = os.path.join(output_dir, 'factory_trajectories_val.csv')
    test_file = os.path.join(output_dir, 'factory_trajectories_test.csv')
    
    df_train.to_csv(train_file, index=False)
    df_val.to_csv(val_file, index=False)
    df_test.to_csv(test_file, index=False)
    
    print(f"\n✓ Saved train, val, test CSVs")
    print(f"  {train_file}")
    print(f"  {val_file}")
    print(f"  {test_file}")
    print(f"{'='*80}\n")
    
    return {'train': df_train, 'val': df_val, 'test': df_test}
# ...existing code...


# ============================================================================
# SECTION 8: MAIN
# ============================================================================

def main():
    """Main execution pipeline."""
    
    print("\n" + "="*80)
    print("OPC EXPERT TRAJECTORY GENERATOR - Phase 1.2 (Production Ready)")
    print("="*80)
    
    # [1] Load emission factors
    print("\n[1] Loading emission factors...")
    ef = EmissionFactors(Config.EMISSION_FACTORS_FILE)
    print(f"    {ef}")
    
    # [2] Generate trajectories
    print("\n[2] Generating trajectories...")
    builder = ExpertTrajectoryBuilder(num_trajectories=Config.NUM_TRAJECTORIES, 
                                       config=Config, 
                                       emission_factors=ef)
    builder.generate_all_trajectories()
    
    # [3] Convert to DataFrame
    print("[3] Converting to DataFrame...")
    df = builder.to_dataframe()
    print(f"    ✓ {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"    Columns: {list(df.columns)}")
    
    # [4] Validate
    print("\n[4] Validating...")
    validate_trajectories(df, Config)
    
    # [5] Save full dataset
    print("[5] Saving full dataset...")
    builder.save_csv(os.path.join(Config.OUTPUT_DIR, 'factory_trajectories.csv'))
    
    # [6] Split into train/val/test
    print("\n[6] Splitting into train/val/test...")
    splits = split_and_save_trajectories(df, output_dir=Config.OUTPUT_DIR)
    
    # [7] Summary
    print("="*80)
    print("✓ PHASE 1.2 COMPLETE - ALL FILES GENERATED SUCCESSFULLY")
    print("="*80)
    print("\nGenerated files:")
    print(f"  1. {os.path.join(Config.OUTPUT_DIR, 'factory_trajectories.csv')}")
    print(f"     └─ Full dataset: {len(df):,} timesteps × 23 features")
    print(f"  2. {os.path.join(Config.OUTPUT_DIR, 'factory_trajectories_train.csv')}")
    print(f"     └─ Training set: {len(splits['train']):,} samples (70%)")
    print(f"  3. {os.path.join(Config.OUTPUT_DIR, 'factory_trajectories_val.csv')}")
    print(f"     └─ Validation set: {len(splits['val']):,} samples (15%)")
    print(f"  4. {os.path.join(Config.OUTPUT_DIR, 'factory_trajectories_test.csv')}")
    print(f"     └─ Test set: {len(splits['test']):,} samples (15%)")
    print("\nNext Steps:")
    print("  - Phase 1.3: Train XGBoost surrogates for clinker phases")
    print("  - Phase 1.4: Train Decision Transformer on expert trajectories")
    print("  - Phase 2.0: Multi-objective optimization using surrogates")
    print("="*80 + "\n")
    
    return df, splits


if __name__ == "__main__":
    df, splits = main()
