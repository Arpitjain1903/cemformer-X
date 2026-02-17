import shap
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

def get_model_explanation(input_data):
    """
    High-Fidelity XAI (Explainable AI) for the Cemformer-X Digital Twin.
    Explains the impact of 20 features on Clinker Quality (C3S).
    """
    # 1. Load the High-Fidelity Surrogate
    model_path = Path('baselines/xgboost_surrogates/saved_models/quality_surrogate.pkl')
    if not model_path.exists():
        return ["🔴 Error: Quality surrogate model not found. Run train_surrogates.py first."]
    
    model = joblib.load(model_path)
    
    # 2. Define the 20 features exactly as they appear in your training data
    feature_names = [
        'alpha', 'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 
        'LSF', 'SM', 'AM', 'lagged_LSF', 
        'kiln_speed', 'feed_rate', 'coal_ratio', 'waste_ratio',
        'primary_air_flow', 'tertiary_air_flow', 'kiln_temp', 
        'Alite_C3S_pct', 'Belite_C2S_pct', 
        'total_CO2_kg', 'exergy_efficiency_pct'
    ]

    # Ensure input_data is a DataFrame with correct names
    if isinstance(input_data, np.ndarray):
        input_data = pd.DataFrame(input_data, columns=feature_names)

    # 3. SHAP Calculation
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)
    
    # 4. Generate Visual Summary (Saved as image for your report)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, input_data, show=False)
    plt.tight_layout()
    plt.savefig('results/figures/shap_explanation.png')
    plt.close()

    # 5. Build Textual Explanation
    explanation = ["**AI Decision Logic Analysis:**"]
    
    # Identify top 5 contributors for the first sample
    sample_shap = shap_values[0]
    # Sort by absolute impact
    top_indices = np.argsort(np.abs(sample_shap))[::-1][:5]
    
    for i in top_indices:
        val = sample_shap[i]
        name = feature_names[i]
        direction = "increased" if val > 0 else "decreased"
        explanation.append(f"• **{name}**: Impacted Alite (C3S) by {val:+.4f} ({direction} quality)")
            
    explanation.append("\n📈 *Summary plot saved to results/figures/shap_explanation.png*")
    return explanation