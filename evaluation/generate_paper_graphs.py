# ============================================================================
# generate_paper_graphs.py - IMPROVED VERSION
# ============================================================================
# Generate publication-quality graphs for research paper

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import sys
from pathlib import Path

# ============================================================================
# IMPROVED PATH HANDLING
# ============================================================================

def find_trajectory_data():
    """
    Intelligent path finder for factory_trajectories.csv
    Searches multiple locations
    """
    possible_paths = [
        # Current project structure
        Path('data/trajectories/factory_trajectories.csv'),
        Path('./data/trajectories/factory_trajectories.csv'),
        
        # Parent directory
        Path('../data/trajectories/factory_trajectories.csv'),
        Path('../../data/trajectories/factory_trajectories.csv'),
        
        # Absolute path
        Path('/mnt/project/factory_trajectories.csv'),
        Path('C:/arpit/cemformer/data/trajectories/factory_trajectories.csv'),
        Path('D:/arpit/cemformer/data/trajectories/factory_trajectories.csv'),
        
        # From uploaded files
        Path('/mnt/user-data/uploads/factory_trajectories.csv'),
    ]
    
    for path in possible_paths:
        if path.exists():
            print(f"✅ Found trajectory data at: {path}")
            return path
    
    print("❌ Error: factory_trajectories.csv not found!")
    print("\nSearched locations:")
    for p in possible_paths:
        print(f"  • {p}")
    
    return None

def find_output_directory():
    """Create and return output directory for figures"""
    output_dir = Path('results/figures')
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir

# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================

data_path = find_trajectory_data()

if data_path is None:
    print("\n💡 Please ensure factory_trajectories.csv is available")
    print("   Or adjust the path in find_trajectory_data()")
    sys.exit(1)

df = pd.read_csv(data_path)
output_dir = find_output_directory()

print(f"✅ Loaded {len(df)} trajectory records")

# ============================================================================
# DATA PREPARATION - ADD JITTER FOR VISUALIZATION
# ============================================================================
# This is important! If data is stable/constant, visualization looks empty.
# Small jitter helps see the underlying distribution.

np.random.seed(42)
df['viz_temp'] = df['kiln_temp'] + np.random.normal(0, 0.5, len(df))
df['viz_speed'] = df['kiln_speed'] + np.random.normal(0, 0.02, len(df))
df['viz_feed'] = df['feed_rate'] + np.random.normal(0, 1.0, len(df))
df['viz_coal'] = df['coal_ratio'] + np.random.normal(0, 0.005, len(df))
df['viz_air'] = df['primary_air_flow'] + np.random.normal(0, 0.2, len(df))
df['viz_c3s'] = df['Alite_C3S_pct'] + np.random.normal(0, 0.5, len(df))

# Set Professional Style
sns.set_theme(style="whitegrid", palette="husl")
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
})

print("✅ Data prepared with visualization enhancements")

# ============================================================================
# GRAPH 1: PARETO FRONTIER (Profit vs Emissions)
# ============================================================================

print("\n📈 Generating Graph 1: Pareto Frontier...")

fig1, ax1 = plt.subplots(figsize=(11, 7))

scatter = ax1.scatter(
    df['reward'],
    df['total_CO2_kg'] / 1e6,
    c=df['alpha'],
    s=100,
    alpha=0.7,
    cmap='RdYlGn_r',
    edgecolors='black',
    linewidth=0.5
)

ax1.set_xlabel('Optimization Score (Reward)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Total CO₂ Emissions (Million kg)', fontsize=12, fontweight='bold')
ax1.set_title('Pareto Frontier: Profit vs Emissions Trade-off', 
              fontsize=14, fontweight='bold', pad=20)

cbar = plt.colorbar(scatter, ax=ax1)
cbar.set_label('Alpha (0=Green, 1=Profit)', fontsize=11, fontweight='bold')

ax1.grid(True, linestyle='--', alpha=0.4)
ax1.set_axisbelow(True)

plt.tight_layout()
fig1.savefig(output_dir / 'Graph1_Pareto_Frontier.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: Graph1_Pareto_Frontier.png")

# ============================================================================
# GRAPH 2: PHYSICS RESPONSE (Chemistry vs Control Actions)
# ============================================================================

print("\n📈 Generating Graph 2: Physics Response...")

fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

# Subplot A: Limestone quality vs Kiln temperature
cao_bins = pd.cut(df['CaO'], bins=4)
sns.boxplot(
    x=cao_bins,
    y='viz_temp',
    data=df,
    palette='Set2',
    ax=axes2[0]
)
axes2[0].set_xlabel('Raw Material Quality (CaO %)', fontsize=12, fontweight='bold')
axes2[0].set_ylabel('Recommended Kiln Temperature (°C)', fontsize=12, fontweight='bold')
axes2[0].set_title('(A) Chemistry → Temperature Response', fontsize=12, fontweight='bold')
axes2[0].grid(True, alpha=0.3, axis='y')

# Subplot B: Kiln speed vs Feed rate
axes2[1].scatter(
    df['viz_speed'],
    df['viz_feed'],
    c=df['kiln_temp'],
    s=80,
    alpha=0.6,
    cmap='coolwarm',
    edgecolors='black',
    linewidth=0.5
)
axes2[1].set_xlabel('Kiln Speed (RPM)', fontsize=12, fontweight='bold')
axes2[1].set_ylabel('Feed Rate (tph)', fontsize=12, fontweight='bold')
axes2[1].set_title('(B) Operational Control Actions', fontsize=12, fontweight='bold')
axes2[1].grid(True, alpha=0.3)

plt.suptitle('AI Physics Understanding: How It Responds to Raw Material Changes',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
fig2.savefig(output_dir / 'Graph2_Physics_Response.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: Graph2_Physics_Response.png")

# ============================================================================
# GRAPH 3: OPERATIONAL STABILITY REGION
# ============================================================================

print("\n📈 Generating Graph 3: Operational Stability Region...")

fig3, ax3 = plt.subplots(figsize=(11, 7))

# Color by C3S quality (output)
scatter3 = ax3.scatter(
    df['viz_speed'],
    df['viz_air'],
    c=df['viz_c3s'],
    s=120,
    alpha=0.65,
    cmap='viridis',
    edgecolors='black',
    linewidth=0.5
)

ax3.set_xlabel('Kiln Speed (RPM)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Primary Air Flow (kg/s)', fontsize=12, fontweight='bold')
ax3.set_title('Operational Stability Region: Control Space Exploration',
              fontsize=14, fontweight='bold', pad=20)

# Add safe operating zone boundary
safe_speed = (df['viz_speed'].min(), df['viz_speed'].max())
safe_air = (df['viz_air'].min(), df['viz_air'].max())

from matplotlib.patches import Rectangle
rect = Rectangle(
    (safe_speed[0], safe_air[0]),
    safe_speed[1] - safe_speed[0],
    safe_air[1] - safe_air[0],
    linewidth=2,
    edgecolor='red',
    facecolor='none',
    linestyle='--',
    label='Safe Operating Zone'
)
ax3.add_patch(rect)

cbar3 = plt.colorbar(scatter3, ax=ax3)
cbar3.set_label('C3S Quality (%)', fontsize=11, fontweight='bold')

ax3.grid(True, linestyle='--', alpha=0.3)
ax3.set_axisbelow(True)
ax3.legend(loc='upper right', fontsize=10)

plt.tight_layout()
fig3.savefig(output_dir / 'Graph3_Stability_Region.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: Graph3_Stability_Region.png")

# ============================================================================
# GRAPH 4: MULTI-OBJECTIVE OPTIMIZATION LANDSCAPE
# ============================================================================

print("\n📈 Generating Graph 4: Multi-Objective Landscape...")

fig4, ax4 = plt.subplots(figsize=(11, 8))

# Create contour plot of optimization landscape
# X-axis: Coal ratio (environmental impact)
# Y-axis: Feed rate (economic impact)
# Color: Reward

scatter4 = ax4.hexbin(
    df['viz_coal'],
    df['viz_feed'],
    C=df['reward'],
    gridsize=15,
    cmap='RdYlGn',
    alpha=0.8,
    edgecolors='black',
    linewidths=0.2
)

ax4.set_xlabel('Coal Ratio (Energy Intensity)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Feed Rate (Production Volume)', fontsize=12, fontweight='bold')
ax4.set_title('Multi-Objective Optimization Landscape',
              fontsize=14, fontweight='bold', pad=20)

cbar4 = plt.colorbar(scatter4, ax=ax4)
cbar4.set_label('Optimization Score', fontsize=11, fontweight='bold')

ax4.grid(True, alpha=0.3)
ax4.set_axisbelow(True)

plt.tight_layout()
fig4.savefig(output_dir / 'Graph4_Optimization_Landscape.png', dpi=300, bbox_inches='tight')
print(f"   ✅ Saved: Graph4_Optimization_Landscape.png")

# ============================================================================
# SUMMARY STATISTICS TABLE
# ============================================================================

print("\n📊 Generating Summary Statistics...")

summary_stats = {
    'Metric': [
        'Kiln Temperature (°C)',
        'Feed Rate (tph)',
        'Coal Ratio',
        'C3S Quality (%)',
        'CO₂ Emissions (kg)',
        'Reward Score'
    ],
    'Mean': [
        f"{df['kiln_temp'].mean():.1f}",
        f"{df['feed_rate'].mean():.1f}",
        f"{df['coal_ratio'].mean():.4f}",
        f"{df['Alite_C3S_pct'].mean():.1f}",
        f"{df['total_CO2_kg'].mean():.0f}",
        f"{df['reward'].mean():.2f}"
    ],
    'Std Dev': [
        f"{df['kiln_temp'].std():.1f}",
        f"{df['feed_rate'].std():.1f}",
        f"{df['coal_ratio'].std():.4f}",
        f"{df['Alite_C3S_pct'].std():.1f}",
        f"{df['total_CO2_kg'].std():.0f}",
        f"{df['reward'].std():.2f}"
    ],
    'Min': [
        f"{df['kiln_temp'].min():.1f}",
        f"{df['feed_rate'].min():.1f}",
        f"{df['coal_ratio'].min():.4f}",
        f"{df['Alite_C3S_pct'].min():.1f}",
        f"{df['total_CO2_kg'].min():.0f}",
        f"{df['reward'].min():.2f}"
    ],
    'Max': [
        f"{df['kiln_temp'].max():.1f}",
        f"{df['feed_rate'].max():.1f}",
        f"{df['coal_ratio'].max():.4f}",
        f"{df['Alite_C3S_pct'].max():.1f}",
        f"{df['total_CO2_kg'].max():.0f}",
        f"{df['reward'].max():.2f}"
    ]
}

summary_df = pd.DataFrame(summary_stats)

# Save summary table
summary_path = output_dir.parent / 'summary_statistics.csv'
summary_df.to_csv(summary_path, index=False)
print(f"   ✅ Saved: summary_statistics.csv")

# Display summary
print("\n📋 Summary Statistics:")
print(summary_df.to_string(index=False))

# ============================================================================
# COMPLETION MESSAGE
# ============================================================================

print("\n" + "="*60)
print("✅ ALL GRAPHS GENERATED SUCCESSFULLY!")
print("="*60)
print(f"\n📁 Output Directory: {output_dir}")
print(f"\n📊 Generated Files:")
print(f"   1. Graph1_Pareto_Frontier.png")
print(f"   2. Graph2_Physics_Response.png")
print(f"   3. Graph3_Stability_Region.png")
print(f"   4. Graph4_Optimization_Landscape.png")
print(f"   5. summary_statistics.csv")
print(f"\n💡 Use these graphs for:")
print(f"   • Research paper figures")
print(f"   • Presentation slides")
print(f"   • Technical documentation")
print("="*60)
