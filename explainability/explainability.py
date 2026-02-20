# ============================================================================
# EXPLAINABILITY.PY - SHAP Analysis and Feature Importance
# ============================================================================

import numpy as np
import plotly.graph_objects as go

class ExplainabilityAnalyzer:
    """
    Provides explainability for model decisions using SHAP-like analysis
    (Simplified version without full SHAP library for speed)
    """
    
    def __init__(self):
        self.feature_names = [
            'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'kiln_speed', 
            'feed_rate', 'coal_ratio', 'waste_ratio'
        ]
    
    def calculate_feature_importance(self, current_state, baseline_state, model_fn):
        """
        Calculate approximate feature importance by perturbation
        
        Args:
            current_state: Current kiln state
            baseline_state: Baseline/reference state
            model_fn: Function that returns prediction
        
        Returns:
            Dict mapping features to importance scores
        """
        importance = {}
        baseline_pred = model_fn(baseline_state)
        current_pred = model_fn(current_state)
        
        for i, feature_name in enumerate(self.feature_names):
            # Perturb feature
            perturbed = baseline_state.copy()
            perturbed[i] = current_state[i]
            perturbed_pred = model_fn(perturbed)
            
            # Calculate contribution
            importance[feature_name] = abs(perturbed_pred - baseline_pred)
        
        return importance
    
    def explain_kiln_speed_decision(self, cao, current_temp):
        """
        Generate human-readable explanation for kiln speed recommendation
        
        EXAMPLE:
            "High CaO (64.5%) requires faster kiln speed to ensure complete
             reaction. Temperature is adequate (1445°C), so increase speed by 0.3 RPM."
        """
        explanation = []
        
        if cao > 65:
            explanation.append("High CaO content (>65%) requires faster rotation")
        if cao < 63:
            explanation.append("Low CaO content (<63%) allows slower speed")
        
        if current_temp < 1430:
            explanation.append("Temperature is low - maintain/reduce speed")
        elif current_temp > 1470:
            explanation.append("Temperature is high - can increase speed")
        
        return " | ".join(explanation) if explanation else "Balanced approach recommended"

# Create visualization for feature importance
def create_importance_plot(importance_dict):
    """Create Plotly bar chart for feature importance"""
    
    features = list(importance_dict.keys())
    values = list(importance_dict.values())
    
    # Normalize to 0-100
    max_val = max(values)
    normalized = [(v / max_val * 100) for v in values]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=features,
        y=normalized,
        marker_color='steelblue',
        text=[f"{v:.0f}%" for v in normalized],
        textposition='auto'
    ))
    
    fig.update_layout(
        title="Feature Importance for Current Recommendation",
        xaxis_title="Features",
        yaxis_title="Importance (%)",
        height=400,
        template='plotly_white'
    )
    
    return fig