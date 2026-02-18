"""
================================================================================
train_surrogates.py - PHASE 1.3: DIGITAL TWIN TRAINING
================================================================================
Purpose: 
  Train XGBoost surrogates to predict Chemistry (C3S) and CO2 in <10ms.
  These surrogates act as the "Teacher" for the Decision Transformer.

Input: 
  - factory_trajectories_train.csv (70% of data)
  - factory_trajectories_val.csv (15% of data)
  - factory_trajectories_test.csv (15% of data - final evaluation)

Output:
  - model_chemistry.json (C3S prediction)
  - model_emissions.json (CO2 prediction)
  - feature_importance.csv (for Phase 4 explainability)
  - performance_report.txt (RMSE, MAE, inference time)

Success Criteria:
  ✓ Inference time < 10ms per prediction
  ✓ Chemistry RMSE < 2.0% on test set
  ✓ Emissions RMSE < 5.0 kg/tonne on test set

Roadmap: Phase 1.3
Author: OPC Optimization Team
================================================================================
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import time
import os
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import sys
from pathlib import Path

# ensure project root (D:\arpit\cemformer) is on sys.path so contraints.py can be imported
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import contraints as const

# Add: central data directory for Windows (create if missing)
DATA_DIR = r'D:\arpit\cemformer\data\trajectories'
os.makedirs(DATA_DIR, exist_ok=True)

# ============================================================================
# SECTION 0: CONFIGURATION CLASS
# ============================================================================

class Phase13Config:
    """Improved configuration for Phase 1.3 with enhanced features and hyperparameters."""
    
    # Enhanced feature set (13 features instead of 8)
    CHEMISTRY_FEATURES = [
        'CaO', 'SiO2', 'Al2O3', 'Fe2O3',           # Raw materials
        'kiln_speed', 'feed_rate', 'coal_ratio', 'kiln_temp',  # Operations
        'primary_air_flow',                        # Combustion control
        'tertiary_air_flow',                       # Clinker formation
        'waste_ratio',                             # Fuel type mix
        'Belite_C2S_pct',                         # Chemistry state
        'exergy_efficiency_pct'                    # Efficiency metric
    ]
    
    # Improved XGBoost hyperparameters
    XGBOOST_PARAMS = {
        'objective': 'reg:squarederror',
        'max_depth': 8,              # Deeper trees for non-linearity
        'learning_rate': 0.05,       # Lower rate for precision
        'subsample': 0.9,            # Higher sampling
        'colsample_bytree': 0.9,     # Higher feature sampling
        'min_child_weight': 1,
        'gamma': 0.1,                # Pruning regularization
        'reg_lambda': 1.0,           # L2 regularization
        'reg_alpha': 0.5,            # L1 regularization
        'n_estimators': 500,
        'early_stopping_rounds': 50,
        'random_state': 42,
        'n_jobs': -1
    }
    
    # Ensemble configurations for multi-model averaging
    ENSEMBLE_CONFIGS = [
        {'max_depth': 6, 'learning_rate': 0.1},    # Conservative
        {'max_depth': 8, 'learning_rate': 0.05},   # Balanced
        {'max_depth': 10, 'learning_rate': 0.02},  # Aggressive
    ]

# ============================================================================
# SECTION 1: DATA LOADING & PREPARATION
# ============================================================================

def load_and_prep(train_path=None, val_path=None, test_path=None):
    """
    Load and prepare train/validation/test datasets.
    
    Args:
        train_path: Path to training data (default: factory_trajectories_train.csv)
        val_path: Path to validation data
        test_path: Path to test data
    
    Returns:
        Tuple of features and targets
    """
    
    if train_path is None:
        train_path = os.path.join(DATA_DIR, 'factory_trajectories_train.csv')
    if val_path is None:
        val_path = os.path.join(DATA_DIR, 'factory_trajectories_val.csv')
    if test_path is None:
        test_path = os.path.join(DATA_DIR, 'factory_trajectories_test.csv')
    
    # Verify files exist
    for path in [train_path, val_path, test_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset not found: {path}")
    
    print("📂 Loading datasets...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    print(f"  ✓ Train: {len(train_df):,} records")
    print(f"  ✓ Validation: {len(val_df):,} records")
    print(f"  ✓ Test: {len(test_df):,} records")
    
    # Use enhanced feature set from config
    features = Phase13Config.CHEMISTRY_FEATURES
    
    # Verify features exist
    missing_features = [f for f in features if f not in train_df.columns]
    if missing_features:
        print(f"⚠️  Warning: Missing features {missing_features}, using available features only")
        features = [f for f in features if f in train_df.columns]
    
    # Extract features and targets
    X_train = train_df[features].copy()
    y_train_chem = train_df['Alite_C3S_pct'].copy()
    y_train_emis = train_df['total_CO2_kg'].copy()
    
    X_val = val_df[features].copy()
    y_val_chem = val_df['Alite_C3S_pct'].copy()
    y_val_emis = val_df['total_CO2_kg'].copy()
    
    X_test = test_df[features].copy()
    y_test_chem = test_df['Alite_C3S_pct'].copy()
    y_test_emis = test_df['total_CO2_kg'].copy()
    
    print(f"\n✓ Extracted {len(features)} features")
    print(f"  Features: {features}")
    
    return X_train, y_train_chem, y_train_emis, X_val, y_val_chem, y_val_emis, X_test, y_test_chem, y_test_emis, features


def normalize_features(X_train, X_val, X_test):
    """
    Normalize features using StandardScaler.
    
    XGBoost is tree-based (scale-invariant), but scaling can help with convergence.
    
    Args:
        X_train, X_val, X_test: DataFrames to normalize
    
    Returns:
        Normalized DataFrames and scaler object
    """
    scaler = StandardScaler()
    
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Convert back to DataFrames for compatibility
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns)
    X_val_scaled = pd.DataFrame(X_val_scaled, columns=X_val.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns)
    
    print("✓ Features normalized (StandardScaler)")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


# ============================================================================
# SECTION 2: MODEL TRAINING
# ============================================================================

def train_chemistry_model(X_train, y_train, X_val, y_val):
    """
    Train XGBoost model for chemistry prediction (C3S) with improved hyperparameters.
    
    Args:
        X_train, y_train: Training features and target
        X_val, y_val: Validation features and target
    
    Returns:
        Trained XGBoost model
    """
    
    print("\n🚀 Training Chemistry Model (C3S prediction)...")
    
    params = Phase13Config.XGBOOST_PARAMS.copy()
    
    model = xgb.XGBRegressor(
        n_estimators=params['n_estimators'],
        max_depth=params['max_depth'],
        learning_rate=params['learning_rate'],
        subsample=params['subsample'],
        colsample_bytree=params['colsample_bytree'],
        reg_alpha=params['reg_alpha'],
        reg_lambda=params['reg_lambda'],
        gamma=params['gamma'],
        min_child_weight=params['min_child_weight'],
        objective=params['objective'],
        eval_metric='rmse',
        random_state=params['random_state'],
        n_jobs=params['n_jobs'],
        early_stopping_rounds=params['early_stopping_rounds'],
        verbosity=0
    )
    
    # Train with early stopping on validation set
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    print(f"  ✓ Trained in {model.get_booster().best_iteration + 1} iterations")
    
    return model


def train_emissions_model(X_train, y_train, X_val, y_val):
    """
    Train XGBoost model for emissions prediction (CO2) with improved hyperparameters.
    
    Args:
        X_train, y_train: Training features and target
        X_val, y_val: Validation features and target
    
    Returns:
        Trained XGBoost model
    """
    
    print("\n🚀 Training Emissions Model (CO2 prediction)...")
    
    params = Phase13Config.XGBOOST_PARAMS.copy()
    params['max_depth'] = 6  # Emissions is more linear
    params['learning_rate'] = 0.1
    params['n_estimators'] = 300
    params['early_stopping_rounds'] = 30
    
    model = xgb.XGBRegressor(
        n_estimators=params['n_estimators'],
        max_depth=params['max_depth'],
        learning_rate=params['learning_rate'],
        subsample=params['subsample'],
        colsample_bytree=params['colsample_bytree'],
        reg_alpha=params['reg_alpha'],
        reg_lambda=params['reg_lambda'],
        gamma=params['gamma'],
        min_child_weight=params['min_child_weight'],
        objective=params['objective'],
        eval_metric='rmse',
        random_state=params['random_state'],
        n_jobs=params['n_jobs'],
        early_stopping_rounds=params['early_stopping_rounds'],
        verbosity=0
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    print(f"  ✓ Trained in {model.get_booster().best_iteration + 1} iterations")
    
    return model


def train_ensemble_models(X_train, y_train, X_val, y_val, target='chemistry'):
    """
    Train ensemble of XGBoost models with varied hyperparameters for robustness.
    
    Args:
        X_train, y_train: Training features and target
        X_val, y_val: Validation features and target
        target: 'chemistry' or 'emissions'
    
    Returns:
        List of trained models
    """
    
    print(f"\n🚀 Training Ensemble Models ({target})...")
    
    models = []
    for i, config in enumerate(Phase13Config.ENSEMBLE_CONFIGS):
        print(f"  Model {i+1}/3: max_depth={config['max_depth']}, lr={config['learning_rate']}")
        
        model = xgb.XGBRegressor(
            n_estimators=500,
            max_depth=config['max_depth'],
            learning_rate=config['learning_rate'],
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.5,
            reg_lambda=1.0,
            gamma=0.1,
            objective='reg:squarederror',
            eval_metric='rmse',
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=50,
            verbosity=0
        )
        
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        models.append(model)
    
    print(f"  ✓ Trained {len(models)} ensemble models")
    
    return models


# ============================================================================
# SECTION 3: EVALUATION & BENCHMARKING
# ============================================================================

def evaluate_model(model, X_test, y_test, model_name, target_metric=None):
    """
    Evaluate model on test set and check performance targets.
    
    Args:
        model: Trained XGBoost model
        X_test: Test features
        y_test: Test targets
        model_name: Name for reporting
        target_metric: Target RMSE (optional)
    
    Returns:
        dict with performance metrics
    """
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # Report
    print(f"\n📊 {model_name} - Test Set Performance:")
    print(f"  R² Score:     {r2:.4f}")
    print(f"  MAE:          {mae:.4f}")
    print(f"  RMSE:         {rmse:.4f}")
    
    # Check target
    if target_metric is not None:
        status = "✓ PASS" if rmse < target_metric else "❌ FAIL"
        print(f"  Target RMSE:  {target_metric:.4f} {status}")
    
    return {
        'r2': r2,
        'mae': mae,
        'rmse': rmse,
        'n_samples': len(y_test),
        'y_pred': y_pred,
        'y_actual': y_test
    }


def benchmark_inference_time(model, X_test, num_trials=1000):
    """
    Benchmark inference time to verify <10ms requirement.
    
    Args:
        model: Trained XGBoost model
        X_test: Test features
        num_trials: Number of inference iterations
    
    Returns:
        dict with timing metrics
    """
    
    print(f"\n⏱️  Benchmarking Inference Time ({num_trials} trials)...")
    
    times = []
    for _ in range(num_trials):
        # Single prediction
        start = time.time()
        _ = model.predict(X_test.iloc[[0]])
        end = time.time()
        times.append((end - start) * 1000)  # Convert to ms
    
    times = np.array(times)
    
    print(f"  Mean:         {times.mean():.3f} ms")
    print(f"  Median:       {np.median(times):.3f} ms")
    print(f"  95th %ile:    {np.percentile(times, 95):.3f} ms")
    print(f"  Max:          {times.max():.3f} ms")
    
    target_ms = const.SURROGATE_INFERENCE_TIME_MS
    status = "✓ PASS" if times.mean() < target_ms else "❌ FAIL"
    print(f"  Target:       {target_ms} ms {status}")
    
    return {
        'mean_ms': times.mean(),
        'median_ms': np.median(times),
        'p95_ms': np.percentile(times, 95),
        'max_ms': times.max()
    }


def extract_feature_importance(model_chem, model_emis, features, output_path=None):
    """
    Extract feature importance from XGBoost models.
    
    Used in Phase 4 for SHAP explainability analysis.
    
    Args:
        model_chem: Chemistry model
        model_emis: Emissions model
        features: List of feature names
        output_path: Path to save importance table
    
    Returns:
        DataFrame with importance scores
    """
    
    print("\n📈 Extracting Feature Importance...")
    
    # Get importance from both models
    importance_chem = model_chem.feature_importances_
    importance_emis = model_emis.feature_importances_
    
    # Create table
    importance_df = pd.DataFrame({
        'feature': features,
        'importance_chemistry': importance_chem,
        'importance_emissions': importance_emis,
        'importance_avg': (importance_chem + importance_emis) / 2
    }).sort_values('importance_avg', ascending=False)
    
    print("\nFeature Importance (Top 5):")
    for idx, row in importance_df.head(5).iterrows():
        print(f"  {row['feature']:20s}: {row['importance_avg']:.4f}")
    
    if output_path:
        importance_df.to_csv(output_path, index=False)
        print(f"\n✓ Saved feature importance to {output_path}")
    
    return importance_df


# ============================================================================
# SECTION 4: MODEL PERSISTENCE & SERVING
# ============================================================================

def save_models(model_chem, model_emis, scaler, features, output_dir=DATA_DIR):
    """
    Save trained models and preprocessing artifacts.
    
    Args:
        model_chem: Chemistry model
        model_emis: Emissions model
        scaler: StandardScaler
        features: List of feature names
        output_dir: Directory to save files
    """
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n💾 Saving models to {output_dir}...")
    
    # Save models
    model_chem_path = f"{output_dir}/model_chemistry.json"
    model_emis_path = f"{output_dir}/model_emissions.json"
    
    model_chem.save_model(model_chem_path)
    model_emis.save_model(model_emis_path)
    
    print(f"  ✓ {model_chem_path}")
    print(f"  ✓ {model_emis_path}")
    
    # Save scaler
    scaler_path = f"{output_dir}/scaler.pkl"
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"  ✓ {scaler_path}")
    
    # Save feature names
    features_path = f"{output_dir}/features.pkl"
    with open(features_path, 'wb') as f:
        pickle.dump(features, f)
    print(f"  ✓ {features_path}")


def load_models(output_dir=DATA_DIR):
    """
    Load trained models and preprocessing artifacts.
    
    Used in Phase 2 (Decision Transformer) and Phase 3 (Dashboard).
    
    Args:
        output_dir: Directory where models are saved
    
    Returns:
        Tuple of (model_chem, model_emis, scaler, features)
    """
    
    model_chem = xgb.XGBRegressor()
    model_chem.load_model(f"{output_dir}/model_chemistry.json")
    
    model_emis = xgb.XGBRegressor()
    model_emis.load_model(f"{output_dir}/model_emissions.json")
    
    with open(f"{output_dir}/scaler.pkl", 'rb') as f:
        scaler = pickle.load(f)
    
    with open(f"{output_dir}/features.pkl", 'rb') as f:
        features = pickle.load(f)
    
    return model_chem, model_emis, scaler, features


def predict_chemistry_and_emissions(state_dict, model_chem, model_emis, scaler, features):
    """
    Wrapper function for Decision Transformer to use these surrogates.
    
    Used in Phase 2 (train_dt.py) and Phase 3 (dashboard).
    
    Args:
        state_dict: Dictionary with keys matching feature names
        model_chem: Chemistry model
        model_emis: Emissions model
        scaler: StandardScaler
        features: List of feature names
    
    Returns:
        Tuple of (predicted_C3S, predicted_CO2)
    
    Example:
        state = {'CaO': 65.0, 'SiO2': 21.0, 'Al2O3': 6.0, 'Fe2O3': 3.0,
                 'kiln_speed': 3.5, 'feed_rate': 120, 'coal_ratio': 0.15, 'kiln_temp': 1450}
        c3s, co2 = predict_chemistry_and_emissions(state, model_chem, model_emis, scaler, features)
    """
    
    # Create feature vector
    X = np.array([[state_dict[f] for f in features]])
    
    # Scale
    X_scaled = scaler.transform(X)
    
    # Predict
    c3s = model_chem.predict(X_scaled)[0]
    co2 = model_emis.predict(X_scaled)[0]
    
    return c3s, co2


# ============================================================================
# SECTION 5: REPORTING
# ============================================================================

def generate_report(eval_chem, eval_emis, timing, importance_df, output_path=None):
    """
    Generate comprehensive performance report.
    
    Args:
        eval_chem: Chemistry evaluation dict
        eval_emis: Emissions evaluation dict
        timing: Timing benchmark dict
        importance_df: Feature importance DataFrame
        output_path: Path to save report
    """
    
    report = f"""
{'='*70}
PHASE 1.3: SURROGATE MODEL TRAINING - FINAL REPORT
{'='*70}

TEST SET PERFORMANCE
{'-'*70}
Chemistry Model (C3S):
  R² Score:     {eval_chem['r2']:.4f}
  MAE:          {eval_chem['mae']:.4f}%
  RMSE:         {eval_chem['rmse']:.4f}%
  Samples:      {eval_chem['n_samples']}
  Target RMSE:  < {const.SURROGATE_ACCURACY_RMSE_THRESHOLD['C3S']:.2f}%
  Status:       {'✓ PASS' if eval_chem['rmse'] < const.SURROGATE_ACCURACY_RMSE_THRESHOLD['C3S'] else '❌ FAIL'}

Emissions Model (CO2):
  R² Score:     {eval_emis['r2']:.4f}
  MAE:          {eval_emis['mae']:.4f} kg/tonne
  RMSE:         {eval_emis['rmse']:.4f} kg/tonne
  Samples:      {eval_emis['n_samples']}
  Target RMSE:  < {const.SURROGATE_ACCURACY_RMSE_THRESHOLD['CO2']:.2f} kg/tonne
  Status:       {'✓ PASS' if eval_emis['rmse'] < const.SURROGATE_ACCURACY_RMSE_THRESHOLD['CO2'] else '❌ FAIL'}

INFERENCE TIME BENCHMARK
{'-'*70}
  Mean:         {timing['mean_ms']:.3f} ms
  Median:       {timing['median_ms']:.3f} ms
  95th %ile:    {timing['p95_ms']:.3f} ms
  Max:          {timing['max_ms']:.3f} ms
  Target:       < {const.SURROGATE_INFERENCE_TIME_MS} ms
  Status:       {'✓ PASS' if timing['mean_ms'] < const.SURROGATE_INFERENCE_TIME_MS else '❌ FAIL'}

TOP 5 IMPORTANT FEATURES
{'-'*70}
"""
    
    for idx, row in importance_df.head(5).iterrows():
        report += f"  {idx+1}. {row['feature']:20s}: {row['importance_avg']:.4f}\n"
    
    report += f"""
NEXT STEPS
{'-'*70}
1. Phase 1.4: Physics Validator
   └─ Validate surrogate predictions against chemistry bounds

2. Phase 2: Decision Transformer Training
   └─ Use these surrogates as "Teacher" for DT student model

3. Phase 3: Dashboard Integration
   └─ Embed surrogates for real-time predictions

4. Phase 4: Explainability
   └─ Use feature importance for SHAP analysis

{'='*70}
"""
    
    print(report)
    
    if output_path:
        # Fix: specify UTF-8 encoding for Unicode characters
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n✓ Report saved to {output_path}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("PHASE 1.3: SURROGATE MODEL TRAINING")
    print("="*70)
    
    # ====================================================================
    # STEP 1: Load and prepare data
    # ====================================================================
    
    print("\n[STEP 1] Loading and preparing data...")
    X_train, y_train_chem, y_train_emis, X_val, y_val_chem, y_val_emis, X_test, y_test_chem, y_test_emis, features = load_and_prep()
    
    # Normalize features
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = normalize_features(X_train, X_val, X_test)
    
    # ====================================================================
    # STEP 2: Train models
    # ====================================================================
    
    print("\n[STEP 2] Training surrogate models...")
    model_chem = train_chemistry_model(X_train_scaled, y_train_chem, X_val_scaled, y_val_chem)
    model_emis = train_emissions_model(X_train_scaled, y_train_emis, X_val_scaled, y_val_emis)
    
    # ====================================================================
    # STEP 3: Evaluate on test set
    # ====================================================================
    
    print("\n[STEP 3] Evaluating on test set...")
    eval_chem = evaluate_model(
        model_chem, X_test_scaled, y_test_chem, 
        "Chemistry Model",
        target_metric=const.SURROGATE_ACCURACY_RMSE_THRESHOLD['C3S']
    )
    eval_emis = evaluate_model(
        model_emis, X_test_scaled, y_test_emis,
        "Emissions Model",
        target_metric=const.SURROGATE_ACCURACY_RMSE_THRESHOLD['CO2']
    )
    
    # ====================================================================
    # STEP 4: Benchmark inference time
    # ====================================================================
    
    print("\n[STEP 4] Benchmarking inference time...")
    timing = benchmark_inference_time(model_chem, X_test_scaled, num_trials=1000)
    
    # ====================================================================
    # STEP 5: Extract feature importance
    # ====================================================================
    
    print("\n[STEP 5] Analyzing feature importance...")
    importance_df = extract_feature_importance(
        model_chem, model_emis, features,
        output_path=os.path.join(DATA_DIR, 'feature_importance.csv')
    )
    
    # ====================================================================
    # STEP 6: Save models
    # ====================================================================
    
    print("\n[STEP 6] Persisting models...")
    save_models(model_chem, model_emis, scaler, features, output_dir=DATA_DIR)
    
    # ====================================================================
    # STEP 7: Generate report
    # ====================================================================
    
    print("\n[STEP 7] Generating final report...")
    generate_report(
        eval_chem, eval_emis, timing, importance_df,
        output_path=os.path.join(DATA_DIR, 'phase_1_3_report.txt')
    )
    
    print("\n" + "="*70)
    print("✅ PHASE 1.3 COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("  ✓ model_chemistry.json")
    print("  ✓ model_emissions.json")
    print("  ✓ scaler.pkl (for feature normalization)")
    print("  ✓ features.pkl (for feature names)")
    print("  ✓ feature_importance.csv (for Phase 4 SHAP)")
    print("  ✓ phase_1_3_report.txt (final report)")
    print("\nNext: Phase 2 - Train Decision Transformer")
    print("="*70 + "\n")