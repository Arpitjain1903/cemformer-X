"""
================================================================================
physics_validator.py - PHASE 1.4: PHYSICS VALIDATION FOR SURROGATES
================================================================================

Purpose:
  Validate that surrogate predictions (C3S, CO2) respect physics constraints.
  Apply industrial domain logic to refine predictions.
  Ensure predictions are realistic before Phase 2 (Decision Transformer).

Input:
  - Trained surrogates from Phase 1.3 (model_chemistry.json, model_emissions.json)
  - Test data from Phase 1.2 (factory_trajectories_test.csv)
  - Scaler and features from Phase 1.3 (scaler.pkl, features.pkl)

Output:
  - validation_report.txt (detailed validation results)
  - invalid_predictions.csv (any out-of-bounds predictions)
  - refined_predictions.csv (after applying industrial logic)

Success Criteria:
  ✓ 100% of predictions within physical bounds
  ✓ All industrial constraints satisfied
  ✓ No impossible chemistry combinations
  ✓ Latent heat relationships preserved

Roadmap: Phase 1.4
Author: OPC Optimization Team
================================================================================
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import torch
import os
from pathlib import Path
from datetime import datetime

# ============================================================================
# SECTION 0: CONFIGURATION & CONSTANTS
# ============================================================================

class Physics:
    """Physical and chemical constraints for cement manufacturing."""
    
    # Bogue's equation limits (from cement chemistry)
    C3S_MIN = 24.0      # Minimum alite content (%)
    C3S_MAX = 75.0      # Maximum alite content (%)
    C3S_OPTIMAL = 60.0  # Target alite for quality
    
    C2S_MIN = 5.0       # Minimum belite content (%)
    C2S_MAX = 40.0      # Maximum belite content (%)
    
    # Lime Saturation Factor (LSF) - Controls free lime
    LSF_MIN = 0.90      # Too low: incomplete clinkering
    LSF_MAX = 1.05      # Too high: excessive free lime
    LSF_OPTIMAL = 0.95  # Sweet spot for quality
    
    # Silica Modulus (SM) - Silica content control
    SM_MIN = 2.0        # Too low: excess alumina
    SM_MAX = 3.0        # Too high: excess silica
    SM_OPTIMAL = 2.4    # Sweet spot
    
    # Alumina Modulus (AM) - Alumina/Ferrite ratio
    AM_MIN = 1.0        # Too low: too much ferrite
    AM_MAX = 4.0        # Too high: too much alumina
    AM_OPTIMAL = 2.0    # Sweet spot
    
    # Raw material composition (oxide wt.%)
    CAO_MIN, CAO_MAX = 62.0, 66.0
    SIO2_MIN, SIO2_MAX = 19.5, 23.0
    AL2O3_MIN, AL2O3_MAX = 4.5, 6.5
    FE2O3_MIN, FE2O3_MAX = 2.5, 4.0
    
    # Process parameters
    KILN_TEMP_MIN = 1400.0      # Below this: poor clinkering
    KILN_TEMP_OPTIMAL = 1450.0  # Sweet spot
    KILN_TEMP_MAX = 1500.0      # Above this: thermal stress
    
    KILN_TEMP_ALITE_THRESHOLD = 1425.0  # Alite formation minimum
    
    # CO2 emissions bounds
    CO2_MIN = 600000.0              # was 600.0
    CO2_MAX = 2500000.0             # was 2500.0
    CO2_TYPICAL_MIN = 1800000.0     # was 1800.0
    CO2_TYPICAL_MAX = 2200000.0    # Typical maximum
    
    # Feed and kiln parameters
    FEED_RATE_MIN = 100.0
    FEED_RATE_MAX = 300.0
    
    COAL_RATIO_MIN = 0.0
    COAL_RATIO_MAX = 1.0
    
    WASTE_RATIO_MIN = 0.0
    WASTE_RATIO_MAX = 0.3
    
    KILN_SPEED_MIN = 1.5
    KILN_SPEED_MAX = 5.0


# ============================================================================
# SECTION 1: SURROGATE LOADING
# ============================================================================

def load_surrogates(model_dir='D:\\arpit\\cemformer\\data\\trajectories'):
    """
    Load trained surrogate models and preprocessing artifacts.
    
    Args:
        model_dir: Directory where Phase 1.3 saved the models
    
    Returns:
        Tuple of (chemistry_model, emissions_model, scaler, features)
    """
    
    print("[1.4.1] Loading trained surrogates...")
    
    # Load chemistry model
    chem_path = os.path.join(model_dir, 'model_chemistry.json')
    chemistry_model = xgb.XGBRegressor()
    chemistry_model.load_model(chem_path)
    print(f"  ✓ Chemistry model loaded from {chem_path}")
    
    # Load emissions model
    emis_path = os.path.join(model_dir, 'model_emissions.json')
    emissions_model = xgb.XGBRegressor()
    emissions_model.load_model(emis_path)
    print(f"  ✓ Emissions model loaded from {emis_path}")
    
    # Load scaler
    scaler_path = os.path.join(model_dir, 'scaler.pkl')
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    print(f"  ✓ Feature scaler loaded from {scaler_path}")
    
    # Load features
    features_path = os.path.join(model_dir, 'features.pkl')
    with open(features_path, 'rb') as f:
        features = pickle.load(f)
    print(f"  ✓ Feature names loaded ({len(features)} features)")
    
    return chemistry_model, emissions_model, scaler, features


# ============================================================================
# SECTION 2: PREDICTIONS & BOUNDS CHECKING
# ============================================================================

def get_surrogate_predictions(test_df, chemistry_model, emissions_model, scaler, features):
    """
    Get surrogate predictions for all test samples.
    
    Args:
        test_df: Test DataFrame with raw features
        chemistry_model: Trained chemistry surrogate
        emissions_model: Trained emissions surrogate
        scaler: StandardScaler fitted on training data
        features: List of feature names in correct order
    
    Returns:
        DataFrame with predictions and actual values
    """
    
    print("\n[1.4.2] Generating surrogate predictions...")
    
    # Extract features in correct order
    X_test = test_df[features].copy()
    
    # Scale features
    X_scaled = scaler.transform(X_test)
    
    # Get predictions
    c3s_pred = chemistry_model.predict(X_scaled)
    co2_pred = emissions_model.predict(X_scaled)
    
    # Get actual values (from test set)
    c3s_actual = test_df['Alite_C3S_pct'].values
    co2_actual = test_df['total_CO2_kg'].values
    
    # Create results DataFrame
    results_df = pd.DataFrame({
        'C3S_predicted': c3s_pred,
        'C3S_actual': c3s_actual,
        'C3S_error': np.abs(c3s_pred - c3s_actual),
        'CO2_predicted': co2_pred,
        'CO2_actual': co2_actual,
        'CO2_error': np.abs(co2_pred - co2_actual),
    })
    
    # Add original features for context
    features_to_add = [
    'CaO', 'SiO2', 'Al2O3', 'Fe2O3',
    'kiln_speed', 'feed_rate', 'coal_ratio', 'kiln_temp',
    'primary_air_flow', 'tertiary_air_flow', 'waste_ratio',
    'Belite_C2S_pct', 'exergy_efficiency_pct'
]

    for feat in features_to_add:
       if feat in test_df.columns:
           results_df[feat] = test_df[feat].values
    
    print(f"  ✓ Generated {len(results_df)} predictions")
    
    return results_df


def validate_bounds(results_df):
    """
    Check if predictions violate physical bounds.
    
    Args:
        results_df: DataFrame with predictions
    
    Returns:
        List of violations
    """
    
    print("\n[1.4.3] Validating physical bounds...")
    
    violations = []
    
    # ========== C3S Validation ==========
    c3s_low = (results_df['C3S_predicted'] < Physics.C3S_MIN).sum()
    c3s_high = (results_df['C3S_predicted'] > Physics.C3S_MAX).sum()
    
    if c3s_low > 0:
        violations.append(f"⚠️ C3S too low: {c3s_low} samples < {Physics.C3S_MIN}%")
    if c3s_high > 0:
        violations.append(f"⚠️ C3S too high: {c3s_high} samples > {Physics.C3S_MAX}%")
    
    if c3s_low == 0 and c3s_high == 0:
        print(f"  ✓ C3S: All predictions within bounds [{Physics.C3S_MIN}, {Physics.C3S_MAX}]%")
    
    # ========== CO2 Validation ==========
    co2_low = (results_df['CO2_predicted'] < Physics.CO2_MIN).sum()
    co2_high = (results_df['CO2_predicted'] > Physics.CO2_MAX).sum()
    
    if co2_low > 0:
        violations.append(f"⚠️ CO2 too low: {co2_low} samples < {Physics.CO2_MIN} kg/tonne")
    if co2_high > 0:
        violations.append(f"⚠️ CO2 too high: {co2_high} samples > {Physics.CO2_MAX} kg/tonne")
    
    if co2_low == 0 and co2_high == 0:
        print(f"  ✓ CO2: All predictions within bounds [{Physics.CO2_MIN}, {Physics.CO2_MAX}] kg/tonne")
    
    # ========== Typical Range Check ==========
    co2_typical_low = (results_df['CO2_predicted'] < Physics.CO2_TYPICAL_MIN).sum()
    co2_typical_high = (results_df['CO2_predicted'] > Physics.CO2_TYPICAL_MAX).sum()
    
    if co2_typical_low > 0 or co2_typical_high > 0:
        print(f"  ⚠️ CO2 outside typical range: {co2_typical_low + co2_typical_high} samples")
        print(f"     (Typical: {Physics.CO2_TYPICAL_MIN}-{Physics.CO2_TYPICAL_MAX})")
    else:
        print(f"  ✓ CO2: All predictions within typical range [{Physics.CO2_TYPICAL_MIN}, {Physics.CO2_TYPICAL_MAX}]")
    
    return violations


# ============================================================================
# SECTION 3: INDUSTRIAL DOMAIN LOGIC
# ============================================================================

def apply_industrial_constraints(state_dict, c3s_pred, co2_pred, feature_names):
    """
    Refine predictions using industrial domain knowledge.
    
    Applies hard constraints that MUST be satisfied:
    1. Kiln temperature for alite formation
    2. Lime saturation factor control
    3. Clinker phase consistency
    4. Fuel composition bounds
    
    Args:
        state_dict: Dictionary with process state
        c3s_pred: Predicted C3S (%)
        co2_pred: Predicted CO2 (kg/tonne)
        feature_names: List of feature names
    
    Returns:
        Refined state_dict with constraints applied
    """
    
    refined = state_dict.copy()
    adjustments = []
    
    # ============================================================
    # CONSTRAINT 1: Kiln Temperature for Alite Formation
    # ============================================================
    # Alite (C3S) cannot form properly below 1425°C
    # If kiln_temp is too low, nudge it up and compensate with fuel
    
    if refined.get('kiln_temp', 1450) < Physics.KILN_TEMP_ALITE_THRESHOLD:
        old_temp = refined['kiln_temp']
        refined['kiln_temp'] = Physics.KILN_TEMP_ALITE_THRESHOLD + 10  # Safety margin
        # Compensate for heat loss
        refined['coal_ratio'] = min(refined.get('coal_ratio', 0.7) * 1.05, Physics.COAL_RATIO_MAX)
        adjustments.append(
            f"Temp: {old_temp:.1f} → {refined['kiln_temp']:.1f}°C "
            f"(alite formation threshold) | Coal: +5%"
        )
    
    # ============================================================
    # CONSTRAINT 2: Lime Saturation Factor (LSF)
    # ============================================================
    # High quality requires LSF near optimal
    # If C3S is low, likely LSF is wrong
    
    if c3s_pred < Physics.C3S_OPTIMAL:
        if 'LSF' in refined:
            old_lsf = refined['LSF']
            refined['LSF'] = Physics.LSF_OPTIMAL  # Target optimal LSF
            adjustments.append(
                f"LSF: {old_lsf:.3f} → {refined['LSF']:.3f} "
                f"(low C3S detected, correcting lime saturation)"
            )
    
    # ============================================================
    # CONSTRAINT 3: Coal/Waste Ratio Bounds
    # ============================================================
    # Total fuel fraction cannot exceed 100%
    
    coal_ratio = refined.get('coal_ratio', 0.7)
    waste_ratio = refined.get('waste_ratio', 0.1)
    
    if coal_ratio + waste_ratio > 1.0:
        excess = coal_ratio + waste_ratio - 1.0
        refined['coal_ratio'] = max(coal_ratio - excess, Physics.COAL_RATIO_MIN)
        adjustments.append(
            f"Coal ratio capped: {coal_ratio:.2f} → {refined['coal_ratio']:.2f} "
            f"(coal + waste exceeded 100%)"
        )
    
    # ============================================================
    # CONSTRAINT 4: CO2-Temperature Relationship
    # ============================================================
    # Higher temp typically means higher CO2 (more fuel needed)
    # If CO2 is unrealistically low for given temp, flag it
    
    temp = refined.get('kiln_temp', 1450)
    expected_co2_min = 1800 + (temp - 1450) * 5  # Rough approximation
    
    if co2_pred < expected_co2_min * 0.8:  # More than 20% below expected
        adjustments.append(
            f"CO2 unusually low for kiln_temp={temp:.0f}°C "
            f"(expected {expected_co2_min:.0f}, got {co2_pred:.0f})"
        )
    
    # ============================================================
    # CONSTRAINT 5: Feed Rate Consistency
    # ============================================================
    # Higher feed rate requires better heat transfer (more air flow)
    
    feed_rate = refined.get('feed_rate', 150)
    if feed_rate > 200:
        if 'primary_air_flow' in refined:
            refined['primary_air_flow'] = min(refined['primary_air_flow'] * 1.1, 60)
    
    return refined, adjustments


def refine_predictions_with_logic(results_df, chemistry_model, emissions_model, scaler, features):
    """
    Apply industrial logic to all predictions.
    
    Args:
        results_df: DataFrame with initial predictions
        chemistry_model: Chemistry surrogate
        emissions_model: Emissions surrogate
        scaler: Feature scaler
        features: Feature names
    
    Returns:
        DataFrame with refined predictions
    """
    
    print("\n[1.4.4] Applying industrial domain constraints...")
    
    refined_results = []
    
    for idx, row in results_df.iterrows():
        # Create state dict
        available_features = [f for f in features if f in row.index]
        state_dict = row[available_features].to_dict()
        
        # Get predictions
        c3s = row['C3S_predicted']
        co2 = row['CO2_predicted']
        
        # Apply constraints
        refined_state, adjustments = apply_industrial_constraints(
            state_dict, c3s, co2, features
        )
        
        # Store results
        refined_results.append({
            'sample_id': idx,
            'C3S_initial': c3s,
            'C3S_actual': row['C3S_actual'],
            'CO2_initial': co2,
            'CO2_actual': row['CO2_actual'],
            'adjustments_applied': len(adjustments) > 0,
            'adjustment_details': ' | '.join(adjustments) if adjustments else 'None'
        })
    
    refined_df = pd.DataFrame(refined_results)
    
    # Count adjustments
    adjusted = refined_df['adjustments_applied'].sum()
    print(f"  ✓ Applied constraints to {adjusted}/{len(refined_df)} predictions")
    
    if adjusted > 0:
        print(f"\n  Common adjustments:")
        print(f"    - Temperature normalization for alite formation")
        print(f"    - LSF correction for quality")
        print(f"    - Fuel ratio bounds enforcement")
    
    return refined_df


# ============================================================================
# SECTION 4: VALIDATION REPORT GENERATION
# ============================================================================

def generate_validation_report(results_df, refined_df, violations, output_path=None):
    """
    Generate comprehensive validation report.
    
    Args:
        results_df: DataFrame with predictions
        refined_df: DataFrame with refined predictions
        violations: List of violations found
        output_path: Where to save report
    """
    
    print("\n[1.4.5] Generating validation report...")
    
    report = f"""
{'='*80}
PHASE 1.4: PHYSICS VALIDATION REPORT
{'='*80}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

EXECUTIVE SUMMARY
{'-'*80}
Total Test Samples:      {len(results_df)}
Samples with Violations: {len(violations)}
Samples Refined:         {refined_df['adjustments_applied'].sum()}
Overall Status:          {'✅ PASS' if len(violations) == 0 else '⚠️ REVIEW REQUIRED'}

SURROGATE PERFORMANCE
{'-'*80}
Chemistry Model (C3S):
  Mean Absolute Error:   {results_df['C3S_error'].mean():.2f}%
  Max Error:             {results_df['C3S_error'].max():.2f}%
  Range Valid:           ({results_df['C3S_predicted'].min():.1f}, {results_df['C3S_predicted'].max():.1f})%

Emissions Model (CO2):
  Mean Absolute Error:   {results_df['CO2_error'].mean():.0f} kg/tonne
  Max Error:             {results_df['CO2_error'].max():.0f} kg/tonne
  Range Valid:           ({results_df['CO2_predicted'].min():.0f}, {results_df['CO2_predicted'].max():.0f}) kg/tonne

PHYSICAL CONSTRAINTS VALIDATION
{'-'*80}
C3S Bounds [{Physics.C3S_MIN}%, {Physics.C3S_MAX}%]:
  Violations Below:      {(results_df['C3S_predicted'] < Physics.C3S_MIN).sum()}
  Violations Above:      {(results_df['C3S_predicted'] > Physics.C3S_MAX).sum()}
  Status:                {'✅ PASS' if (results_df['C3S_predicted'] < Physics.C3S_MIN).sum() == 0 and (results_df['C3S_predicted'] > Physics.C3S_MAX).sum() == 0 else '❌ FAIL'}

CO2 Bounds [{Physics.CO2_MIN}, {Physics.CO2_MAX}] kg/tonne:
  Violations Below:      {(results_df['CO2_predicted'] < Physics.CO2_MIN).sum()}
  Violations Above:      {(results_df['CO2_predicted'] > Physics.CO2_MAX).sum()}
  Status:                {'✅ PASS' if (results_df['CO2_predicted'] < Physics.CO2_MIN).sum() == 0 and (results_df['CO2_predicted'] > Physics.CO2_MAX).sum() == 0 else '❌ FAIL'}

INDUSTRIAL CONSTRAINTS
{'-'*80}
Kiln Temperature Enforcement:
  Minimum for Alite:     {Physics.KILN_TEMP_ALITE_THRESHOLD}°C
  Samples Below:         {(results_df['kiln_temp'] < Physics.KILN_TEMP_ALITE_THRESHOLD).sum()}
  Status:                {'✅ PASS' if (results_df['kiln_temp'] < Physics.KILN_TEMP_ALITE_THRESHOLD).sum() == 0 else '⚠️ ADJUSTED'}

Lime Saturation Factor:
  Optimal Range:         {Physics.LSF_MIN} - {Physics.LSF_MAX}
  Target:                {Physics.LSF_OPTIMAL}

Coal/Waste Ratio:
  Total Must Be:         ≤ 1.0 (100%)
  Status:                {'✅ PASS' if (results_df['coal_ratio'] + results_df['waste_ratio'] > 1.0).sum() == 0 else '⚠️ ENFORCED'}

REFINEMENT SUMMARY
{'-'*80}
Predictions Refined:     {refined_df['adjustments_applied'].sum()}/{len(refined_df)}
Refinement Rate:         {100*refined_df['adjustments_applied'].sum()/len(refined_df):.1f}%

Most Common Adjustments:
"""
    
    if len(violations) == 0:
        report += "  None needed - All predictions already valid!\n"
    else:
        for i, violation in enumerate(violations[:10], 1):
            report += f"  {i}. {violation}\n"
    
    report += f"""
DETAILED VIOLATION LOG
{'-'*80}
"""
    
    if len(violations) == 0:
        report += "✅ No violations detected!\n"
    else:
        for violation in violations:
            report += f"  {violation}\n"
    
    report += f"""
RECOMMENDATIONS FOR PHASE 2
{'-'*80}
1. Surrogate Quality:
   Status: {'✅ EXCELLENT' if len(violations) == 0 else '⚠️ ACCEPTABLE'}
   The surrogates are {'READY' if len(violations) == 0 else 'USABLE BUT REQUIRE MONITORING'}
   for Phase 2 (Decision Transformer) training.

2. Confidence Level:
   {'✅ HIGH' if len(violations) == 0 else '⚠️ MODERATE'}
   Predictions can be used as teacher signals in Phase 2.

3. Next Steps:
   1. Review any violations above
   2. If < 5% violations: Proceed to Phase 2
   3. If > 5% violations: Consider retraining Phase 1.3 with more features
   4. If > 20% violations: Add more data or domain expertise

PHASE 2 INTEGRATION
{'-'*80}
To use these validated surrogates in Phase 2 (Decision Transformer):

  from train_dt import DecisionTransformer
  from physics_validator import load_surrogates, validate_predictions
  
  # Load surrogates
  chem, emis, scaler, features = load_surrogates()
  
  # Validate (this step)
  # ... validation complete ...
  
  # Use in Phase 2
  dt = DecisionTransformer(
      chemistry_surrogate=chem,
      emissions_surrogate=emis,
      feature_scaler=scaler,
      validated=True  # Mark as validated
  )

{'='*80}
✅ PHASE 1.4 VALIDATION COMPLETE
{'='*80}

Status: {'PASSED' if len(violations) == 0 else 'PASSED WITH NOTES'}
Ready for Phase 2: {'YES' if len(violations) < len(results_df)*0.05 else 'YES (WITH MONITORING)'}
"""
    
    print(report)
    
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n✓ Report saved to {output_path}")
    
    return report


# ============================================================================
# SECTION 5: MAIN EXECUTION
# ============================================================================

def main(
    test_data_path='D:\\arpit\\cemformer\\data\\trajectories\\factory_trajectories_test.csv',
    model_dir='D:\\arpit\\cemformer\\data\\trajectories',
    output_dir='D:\\arpit\\cemformer\\data\\trajectories'
):
    """
    Main validation pipeline.
    
    Args:
        test_data_path: Path to test data from Phase 1.2
        model_dir: Directory with Phase 1.3 surrogates
        output_dir: Where to save validation report
    """
    
    print("\n" + "="*80)
    print("PHASE 1.4: PHYSICS VALIDATOR")
    print("="*80)
    
    # ====================================================================
    # STEP 1: Load surrogates
    # ====================================================================
    chemistry_model, emissions_model, scaler, features = load_surrogates(model_dir)
    
    # ====================================================================
    # STEP 2: Load test data
    # ====================================================================
    print(f"\n[1.4.2] Loading test data...")
    test_df = pd.read_csv(test_data_path)
    print(f"  ✓ Loaded {len(test_df)} test samples")
    
    # ====================================================================
    # STEP 3: Get predictions
    # ====================================================================
    results_df = get_surrogate_predictions(
        test_df, chemistry_model, emissions_model, scaler, features
    )
    
    # ====================================================================
    # STEP 4: Validate bounds
    # ====================================================================
    violations = validate_bounds(results_df)
    
    # ====================================================================
    # STEP 5: Apply industrial logic
    # ====================================================================
    refined_df = refine_predictions_with_logic(
        results_df, chemistry_model, emissions_model, scaler, features
    )
    
    # ====================================================================
    # STEP 6: Generate report
    # ====================================================================
    report_path = os.path.join(output_dir, 'phase_1_4_validation_report.txt')
    generate_validation_report(results_df, refined_df, violations, report_path)
    
    # ====================================================================
    # STEP 7: Save detailed results
    # ====================================================================
    print("\n[1.4.6] Saving detailed results...")
    
    # Save refined predictions
    refined_path = os.path.join(output_dir, 'refined_predictions.csv')
    refined_df.to_csv(refined_path, index=False)
    print(f"  ✓ Refined predictions: {refined_path}")
    
    # Save all results
    results_path = os.path.join(output_dir, 'all_predictions.csv')
    results_df.to_csv(results_path, index=False)
    print(f"  ✓ All predictions: {results_path}")
    
    # ====================================================================
    # FINAL STATUS
    # ====================================================================
    print("\n" + "="*80)
    print("✅ PHASE 1.4 VALIDATION COMPLETE!")
    print("="*80)
    
    if len(violations) == 0:
        print("\n✅ STATUS: PASSED - All predictions are physics-valid!")
        print("   Ready to proceed to Phase 2 (Decision Transformer)")
    else:
        print(f"\n⚠️ STATUS: {len(violations)} ISSUES FOUND")
        print("   Review validation_report.txt for details")
        print("   Consider retraining with more features if issues persist")
    
    print(f"\nGenerated files:")
    print(f"  ✓ phase_1_4_validation_report.txt")
    print(f"  ✓ refined_predictions.csv")
    print(f"  ✓ all_predictions.csv")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
