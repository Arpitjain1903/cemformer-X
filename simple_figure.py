#!/usr/bin/env python3
"""
================================================================================
CEMFORMER-X: GENERATE ALL 8 FIGURES - SIMPLE VERSION
================================================================================

COPY THIS ENTIRE SCRIPT AND RUN IT!

Usage:
    python3 generate_all_figures.py

Or paste this into a Python file and run it.

Requirements:
    pip install matplotlib numpy

This will create 8 PNG files ready for your paper!

================================================================================
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path
import os

# Change to current directory
os.chdir(os.path.dirname(os.path.abspath(__file__)) or '.')

print("\n" + "="*80)
print("GENERATING ALL 8 CEMFORMER-X FIGURES")
print("="*80 + "\n")

# ============================================================================
# FIGURE 1: System Architecture
# ============================================================================
print("Creating Figure 1: System Architecture...")

fig, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

ax.text(5, 9.5, 'CemFormer-X: Integrated Supply Chain Architecture', 
        fontsize=18, fontweight='bold', ha='center')

# Manufacturing
mfg_box = FancyBboxPatch((0.5, 6), 2.5, 2.5, boxstyle="round,pad=0.1", 
                          edgecolor='#FF6B6B', facecolor='#FFE5E5', linewidth=2.5)
ax.add_patch(mfg_box)
ax.text(1.75, 7.8, 'Manufacturing', fontsize=12, fontweight='bold', ha='center')
ax.text(1.75, 7.3, 'Decision Transformer\n812K params\nInference: 45ms', 
        fontsize=9, ha='center')

# Bridge
bridge_box = FancyBboxPatch((3.75, 5.5), 2.5, 3.5, boxstyle="round,pad=0.1", 
                             edgecolor='#4ECDC4', facecolor='#E0F7F6', linewidth=2.5)
ax.add_patch(bridge_box)
ax.text(5, 8.5, 'Supply Chain Bridge', fontsize=12, fontweight='bold', ha='center')
ax.text(5, 7.5, 'Real-time Sync\nJoint Optimization\nPareto Frontier', 
        fontsize=9, ha='center')

# Logistics
log_box = FancyBboxPatch((7, 6), 2.5, 2.5, boxstyle="round,pad=0.1", 
                          edgecolor='#6C5CE7', facecolor='#F3E5FF', linewidth=2.5)
ax.add_patch(log_box)
ax.text(8.25, 7.8, 'Logistics', fontsize=12, fontweight='bold', ha='center')
ax.text(8.25, 7.3, 'DDQN Agent\nHybrid Routing\n100K params', fontsize=9, ha='center')

# Results
ax.text(5, 0.8, 'RESULTS: 17.5% CO2 | $1.03M Savings | 98.3% On-Time | 100% Safe', 
        fontsize=11, fontweight='bold', ha='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFE5E5', edgecolor='#FF6B6B', linewidth=2))

plt.tight_layout()
plt.savefig('Figure_1_Architecture.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Figure 1 saved!")

# ============================================================================
# FIGURE 2: DDQN Training Curve
# ============================================================================
print("Creating Figure 2: DDQN Training Curve...")

fig, ax = plt.subplots(figsize=(12, 7))
episodes = np.array([1, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500])
rewards = np.array([-14411, -11208, -6606, -3805, -3803, -6203, -2802, -2202, -2202, -1801, -1801])

ax.plot(episodes, rewards, marker='o', linewidth=2.5, markersize=7, color='#96CEB4', alpha=0.8)
ax.axhline(y=-1801, color='green', linestyle='--', linewidth=2, alpha=0.7)
ax.fill_between(episodes, -15000, rewards, alpha=0.15, color='#96CEB4')

ax.set_xlabel('Training Episode', fontsize=12, fontweight='bold')
ax.set_ylabel('Average Reward', fontsize=12, fontweight='bold')
ax.set_title('DDQN Agent Learning Curve - 88% Improvement', fontsize=14, fontweight='bold', pad=20)
ax.grid(True, alpha=0.3, linestyle='--')
ax.legend(['Average Reward', 'Convergence (-1,801)'], fontsize=11)
ax.set_ylim(-15500, -500)

plt.tight_layout()
plt.savefig('Figure_2_DDQN_Training.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Figure 2 saved!")

# ============================================================================
# FIGURE 3: Pareto Frontier
# ============================================================================
print("Creating Figure 3: Pareto Frontier...")

fig, ax = plt.subplots(figsize=(12, 8))
alpha_vals = np.linspace(0, 1, 11)
profits = np.array([15, 16, 17, 18, 19, 20, 20.5, 21, 21.5, 22, 23])
co2_vals = np.array([540, 535, 530, 520, 515, 510, 510, 505, 500, 495, 480])

scatter = ax.scatter(co2_vals, profits, c=alpha_vals, s=200, alpha=0.7, 
                     cmap='RdYlGn_r', edgecolors='black', linewidth=1.5)
ax.plot(co2_vals, profits, 'k--', alpha=0.3, linewidth=1)

cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Alpha (Profit Preference)', fontsize=11, fontweight='bold')

ax.set_xlabel('CO2 Emissions (kg/ton)', fontsize=12, fontweight='bold')
ax.set_ylabel('Profit per Ton ($/ton)', fontsize=12, fontweight='bold')
ax.set_title('Pareto Frontier: 11 Optimal Solutions', fontsize=14, fontweight='bold', pad=20)
ax.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('Figure_3_Pareto_Frontier.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Figure 3 saved!")

# ============================================================================
# FIGURE 4: Manufacturing Comparison
# ============================================================================
print("Creating Figure 4: Manufacturing Comparison...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Manufacturing System: Baseline vs CemFormer-X', fontsize=16, fontweight='bold')

metrics = [
    ('CO2 per Ton (kg)', [600, 500], -16.7),
    ('Energy per Ton (GJ)', [3.2, 2.8], -12.5),
    ('C3S Compliance (%)', [92, 98], +6.5),
    ('Profit per Ton ($)', [18.50, 21.25], +14.9)
]

for idx, (title, values, improvement) in enumerate(metrics):
    ax = axes[idx // 2, idx % 2]
    bars = ax.bar(['Baseline', 'CemFormer-X'], values, color=['#FF6B6B', '#96CEB4'], 
                  alpha=0.8, edgecolor='black', linewidth=1.5, width=0.6)
    
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
               f'{val:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.text(0.5, max(values)*0.5, f'{improvement:+.1f}%', fontsize=14, fontweight='bold',
           ha='center', bbox=dict(boxstyle='round,pad=0.7', facecolor='yellow', edgecolor='green', linewidth=2))
    
    ax.set_ylabel(title, fontsize=11, fontweight='bold')
    ax.set_title(title.split('(')[0], fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_ylim(0, max(values) * 1.15)

plt.tight_layout()
plt.savefig('Figure_4_Manufacturing_Comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Figure 4 saved!")

# ============================================================================
# FIGURE 5: Bottleneck Analysis
# ============================================================================
print("Creating Figure 5: Bottleneck Analysis...")

fig, ax = plt.subplots(figsize=(12, 7))
bottlenecks = ['Fleet Capacity', 'Storage', 'Route Time', 'Driver Availability', 'Kiln Thermal']
impacts = [33, 20, 15, 10, 5]
colors = ['#FF6B6B', '#FFD93D', '#4ECDC4', '#96CEB4', '#6C5CE7']

bars = ax.barh(bottlenecks, impacts, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

for bar, impact in zip(bars, impacts):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2.,
           f'{impact}%', ha='left', va='center', fontsize=12, fontweight='bold')

ax.set_xlabel('Impact on System Capacity (%)', fontsize=12, fontweight='bold')
ax.set_title('Bottleneck Analysis', fontsize=14, fontweight='bold', pad=20)
ax.set_xlim(0, 40)
ax.grid(True, alpha=0.3, axis='x', linestyle='--')

plt.tight_layout()
plt.savefig('Figure_5_Bottleneck_Analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Figure 5 saved!")

# ============================================================================
# FIGURE 6: CO2 Reduction
# ============================================================================
print("Creating Figure 6: CO2 Reduction...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('CO2 Reduction: Manufacturing + Logistics', fontsize=14, fontweight='bold')

colors_pie = ['#FF6B6B', '#6C5CE7']

ax1 = axes[0]
ax1.pie([1800, 2160], labels=['Manufacturing\n1,800 kg\n(45%)', 'Logistics\n2,160 kg\n(55%)'], 
        autopct='%1.0f%%', colors=colors_pie, startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'})
ax1.set_title('BASELINE: 3,960 kg/day', fontsize=12, fontweight='bold')

ax2 = axes[1]
ax2.pie([1500, 1768], labels=['Manufacturing\n1,500 kg\n(46%)', 'Logistics\n1,768 kg\n(54%)'], 
        autopct='%1.0f%%', colors=colors_pie, startangle=90, textprops={'fontsize': 10, 'fontweight': 'bold'})
ax2.set_title('OPTIMIZED: 3,268 kg/day (-17.5%)', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('Figure_6_CO2_Reduction.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Figure 6 saved!")

# ============================================================================
# FIGURE 7: Inference Time
# ============================================================================
print("Creating Figure 7: Inference Time...")

fig, ax = plt.subplots(figsize=(12, 7))
systems = ['Baseline\n(PID/RF)', 'CemFormer-X\n(Transformer)']
times = [150, 45]
colors = ['#FF6B6B', '#96CEB4']

bars = ax.bar(systems, times, color=colors, alpha=0.8, edgecolor='black', linewidth=2, width=0.6)

for bar, time in zip(bars, times):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
           f'{time} ms', ha='center', va='bottom', fontsize=14, fontweight='bold')

ax.axhline(y=100, color='green', linestyle='--', linewidth=2.5, label='SCADA Requirement (<100ms)', alpha=0.7)
ax.text(0.5, 80, '70% FASTER', fontsize=13, fontweight='bold', ha='center',
       bbox=dict(boxstyle='round,pad=0.7', facecolor='yellow', edgecolor='green', linewidth=2))

ax.set_ylabel('Inference Time (milliseconds)', fontsize=12, fontweight='bold')
ax.set_title('Real-Time Inference Performance', fontsize=14, fontweight='bold', pad=20)
ax.set_ylim(0, 180)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y', linestyle='--')

plt.tight_layout()
plt.savefig('Figure_7_Inference_Time.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Figure 7 saved!")

# ============================================================================
# FIGURE 8: Integration Flow
# ============================================================================
print("Creating Figure 8: Integration Flow...")

fig, ax = plt.subplots(figsize=(14, 8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

ax.text(5, 9.5, 'Supply Chain Integration Flow: Real-Time Data Bridge', 
       fontsize=16, fontweight='bold', ha='center')

# Manufacturing
stage1 = FancyBboxPatch((0.3, 6.5), 2, 2, boxstyle="round,pad=0.1",
                        edgecolor='#FF6B6B', facecolor='#FFE5E5', linewidth=2)
ax.add_patch(stage1)
ax.text(1.3, 7.8, 'MANUFACTURING', fontsize=11, fontweight='bold', ha='center')
ax.text(1.3, 7.2, 'Kiln Output\n3,720 tons/day', fontsize=9, ha='center')

# Bridge
bridge = FancyBboxPatch((3.5, 5.8), 3, 3.4, boxstyle="round,pad=0.1",
                        edgecolor='#4ECDC4', facecolor='#E0F7F6', linewidth=2.5)
ax.add_patch(bridge)
ax.text(5, 8.8, 'REAL-TIME BRIDGE', fontsize=12, fontweight='bold', ha='center')
ax.text(5, 7.8, 'Sync (60s) | Joint Opt', fontsize=9, ha='center')

# Logistics
log = FancyBboxPatch((3.5, 1.5), 3, 2.5, boxstyle="round,pad=0.1",
                     edgecolor='#6C5CE7', facecolor='#F3E5FF', linewidth=2)
ax.add_patch(log)
ax.text(5, 3.6, 'LOGISTICS', fontsize=11, fontweight='bold', ha='center')
ax.text(5, 2.8, '25 trucks | 36,500 km\n180 orders/day', fontsize=9, ha='center')

# Delivery
delivery = FancyBboxPatch((7.5, 1.5), 2, 2.5, boxstyle="round,pad=0.1",
                          edgecolor='#FFD93D', facecolor='#FFFACD', linewidth=2)
ax.add_patch(delivery)
ax.text(8.5, 3.6, 'DELIVERY', fontsize=11, fontweight='bold', ha='center')
ax.text(8.5, 2.7, '98.3%\nOn-Time', fontsize=10, ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('Figure_8_Integration_Flow.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Figure 8 saved!")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("SUCCESS! ALL 8 FIGURES CREATED!")
print("="*80)
print("\nFigures created in current directory:")
print("  1. Figure_1_Architecture.png")
print("  2. Figure_2_DDQN_Training.png")
print("  3. Figure_3_Pareto_Frontier.png")
print("  4. Figure_4_Manufacturing_Comparison.png")
print("  5. Figure_5_Bottleneck_Analysis.png")
print("  6. Figure_6_CO2_Reduction.png")
print("  7. Figure_7_Inference_Time.png")
print("  8. Figure_8_Integration_Flow.png")

print("\nNext steps:")
print("  1. Download all 8 PNG files")
print("  2. Insert into your Word document")
print("  3. Add captions below each figure")
print("  4. Submit your paper!")
print("\n" + "="*80 + "\n")