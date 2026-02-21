# ============================================================================
# explainability.py - FIXED VERSION - Ready to Use
# ============================================================================
# Explain AI decisions in manufacturing system using gradient-based importance

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

class ExplainabilityAnalyzer:
    """
    Explains AI decisions in manufacturing optimization
    Uses gradient-based feature importance and attention analysis
    """
    
    def __init__(self, model=None, device=None):
        """
        Initialize explainability analyzer
        
        Args:
            model: Decision Transformer model
            device: torch device (cuda or cpu)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.model = model
        self.feature_names = [
            'CaO', 'SiO2', 'Al2O3', 'Fe2O3', 'LSF', 'SM', 'AM', 'lagged_LSF',
            'kiln_speed', 'feed_rate', 'coal_ratio', 'waste_ratio', 'kiln_temp'
        ]
    
    def get_feature_importance(self, input_features):
        """
        Calculate feature importance using gradient-based method
        
        Higher importance = larger impact on predictions
        
        Args:
            input_features: numpy array of shape [13] or [1, 13]
        
        Returns:
            Dictionary with feature importance scores
        """
        if isinstance(input_features, np.ndarray):
            if input_features.ndim == 1:
                input_features = input_features.reshape(1, -1)
        
        # Convert to tensor with gradient tracking
        input_tensor = torch.FloatTensor(input_features).to(self.device)
        input_tensor.requires_grad_(True)
        
        # Forward pass through model
        if input_tensor.dim() == 2:
            # Add sequence dimension for Transformer
            input_tensor = input_tensor.unsqueeze(1)  # [batch, 1, 13]
        
        output = self.model(input_tensor)
        
        # Calculate loss as sum of all outputs (what matters for decision)
        loss = output.sum()
        
        # Backpropagate
        loss.backward()
        
        # Get gradients
        gradients = input_tensor.grad.cpu().numpy()[0, 0]  # [13]
        
        # Importance = |gradient * input_value|
        input_values = input_features[0] if input_features.shape[0] == 1 else input_features
        importance = np.abs(gradients * input_values)
        
        # Normalize to [0, 1]
        importance_norm = importance / (importance.max() + 1e-8)
        
        return {
            name: float(imp) for name, imp in zip(self.feature_names, importance_norm)
        }
    
    def get_top_features(self, input_features, top_n=5):
        """
        Get top N most influential features
        
        Args:
            input_features: numpy array [13]
            top_n: number of top features to return
        
        Returns:
            List of tuples (feature_name, importance_score)
        """
        importance = self.get_feature_importance(input_features)
        
        sorted_features = sorted(
            importance.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        return sorted_features[:top_n]
    
    def explain_decision(self, input_features, output_values=None, top_n=5):
        """
        Generate human-readable explanation of AI decision
        
        Args:
            input_features: Current kiln state [13]
            output_values: Optional predicted values
            top_n: Number of top factors to explain
        
        Returns:
            String explanation
        """
        top_features = self.get_top_features(input_features, top_n=top_n)
        
        explanation = "**🤖 AI Decision Explanation**\n\n"
        explanation += "**Top Factors Influencing Recommendation:**\n"
        
        for i, (feature_name, importance) in enumerate(top_features, 1):
            bar = "█" * int(importance * 20)
            explanation += f"{i}. **{feature_name}**: {bar} ({importance*100:.1f}%)\n"
        
        explanation += "\n**What This Means:**\n"
        
        # Add contextual interpretation
        if 'kiln_temp' in dict(top_features):
            explanation += "• Temperature is critical → Focus on thermal management\n"
        
        if 'C aO' in dict(top_features) or 'SiO2' in dict(top_features):
            explanation += "• Chemistry balance matters → Monitor raw materials\n"
        
        if 'coal_ratio' in dict(top_features):
            explanation += "• Fuel efficiency is important → Optimize combustion\n"
        
        if 'feed_rate' in dict(top_features):
            explanation += "• Production rate influences decision → Balance capacity\n"
        
        explanation += "\n**Confidence:** The model uses multiple factors (not single variable).\n"
        explanation += "More factors highlighted = more robust decision.\n"
        
        return explanation
    
    def visualize_importance(self, input_features, save_path=None):
        """
        Create visualization of feature importance
        
        Args:
            input_features: Current state [13]
            save_path: Optional path to save figure
        
        Returns:
            matplotlib figure
        """
        importance = self.get_feature_importance(input_features)
        
        features = list(importance.keys())
        scores = list(importance.values())
        
        # Sort by score
        sorted_idx = np.argsort(scores)[::-1]
        features = [features[i] for i in sorted_idx]
        scores = [scores[i] for i in sorted_idx]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(features)))
        bars = ax.barh(features, scores, color=colors)
        
        ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
        ax.set_title('Feature Importance for AI Decision', fontsize=14, fontweight='bold')
        ax.set_xlim(0, 1)
        
        # Add value labels
        for i, (bar, score) in enumerate(zip(bars, scores)):
            ax.text(score + 0.02, i, f'{score:.3f}', va='center', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Importance plot saved to {save_path}")
        
        return fig
    
    def get_sensitivity_analysis(self, baseline_features, feature_to_vary=0, variation_range=None):
        """
        Show how predictions change when varying one feature
        
        Args:
            baseline_features: Current state [13]
            feature_to_vary: Index of feature to vary (0-12)
            variation_range: Tuple (min, max) for variation
        
        Returns:
            DataFrame with sensitivity results
        """
        if variation_range is None:
            # Default ranges for each feature
            ranges = {
                0: (62, 67),      # CaO
                1: (19, 24),      # SiO2
                2: (4.5, 7.5),    # Al2O3
                3: (2.5, 4.5),    # Fe2O3
                4: (0.92, 0.96),  # LSF
                5: (2.0, 3.0),    # SM
                6: (2.0, 3.0),    # AM
                7: (0.92, 0.96),  # lagged_LSF
                8: (2.0, 5.0),    # kiln_speed
                9: (50, 200),     # feed_rate
                10: (0.05, 0.35), # coal_ratio
                11: (0.0, 0.15),  # waste_ratio
                12: (1400, 1500), # kiln_temp
            }
            variation_range = ranges[feature_to_vary]
        
        results = []
        test_values = np.linspace(variation_range[0], variation_range[1], 11)
        
        for test_val in test_values:
            test_features = baseline_features.copy()
            test_features[feature_to_vary] = test_val
            
            input_tensor = torch.FloatTensor(test_features).unsqueeze(0).unsqueeze(1).to(self.device)
            
            with torch.no_grad():
                output = self.model(input_tensor)
            
            # Extract key metrics
            pred_kiln_speed = output[0, 0, 8].item()
            pred_feed_rate = output[0, 0, 9].item()
            pred_coal = output[0, 0, 10].item()
            
            results.append({
                'varied_value': test_val,
                'kiln_speed': pred_kiln_speed,
                'feed_rate': pred_feed_rate,
                'coal_ratio': pred_coal
            })
        
        return pd.DataFrame(results)
    
    def plot_sensitivity(self, baseline_features, feature_to_vary=0):
        """
        Plot sensitivity analysis results
        
        Args:
            baseline_features: Current state [13]
            feature_to_vary: Index of feature to vary
        
        Returns:
            matplotlib figure
        """
        df = self.get_sensitivity_analysis(baseline_features, feature_to_vary)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        feature_name = self.feature_names[feature_to_vary]
        
        axes[0].plot(df['varied_value'], df['kiln_speed'], 'b-o', linewidth=2)
        axes[0].set_xlabel(f'{feature_name}', fontsize=11)
        axes[0].set_ylabel('Recommended Kiln Speed (RPM)', fontsize=11)
        axes[0].set_title('Speed Response', fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(df['varied_value'], df['feed_rate'], 'g-o', linewidth=2)
        axes[1].set_xlabel(f'{feature_name}', fontsize=11)
        axes[1].set_ylabel('Recommended Feed Rate (tph)', fontsize=11)
        axes[1].set_title('Feed Rate Response', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        axes[2].plot(df['varied_value'], df['coal_ratio'], 'r-o', linewidth=2)
        axes[2].set_xlabel(f'{feature_name}', fontsize=11)
        axes[2].set_ylabel('Coal Ratio', fontsize=11)
        axes[2].set_title('Fuel Response', fontweight='bold')
        axes[2].grid(True, alpha=0.3)
        
        plt.suptitle(f'Sensitivity Analysis: Varying {feature_name}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return fig

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == '__main__':
    # Example (requires trained model)
    print("✅ ExplainabilityAnalyzer ready to use")
    print("\nUsage:")
    print("  1. Load model: model = load_your_decision_transformer()")
    print("  2. Create analyzer: explainer = ExplainabilityAnalyzer(model=model)")
    print("  3. Explain decision: explanation = explainer.explain_decision(input_features)")
    print("  4. Plot importance: fig = explainer.visualize_importance(input_features)")
    print("  5. Analyze sensitivity: df = explainer.get_sensitivity_analysis(input_features, feature_to_vary=0)")
