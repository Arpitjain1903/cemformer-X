# ============================================================================
# logistics_dashboard.py - Week 2 Day 13
# ============================================================================
# Streamlit dashboard for logistics system visualization

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import json
import joblib

# Page config
st.set_page_config(
    page_title="Logistics Optimization Dashboard",
    page_icon="🚚",
    layout="wide"
)

# ============================================================================
# LOAD DATA
# ============================================================================

@st.cache_data
def load_data():
    """Load all logistics data"""
    fleet_df = pd.read_csv('data/trajectories/fleet_data.csv')
    orders_df = pd.read_csv('data/trajectories/orders_data.csv')
    locations_df = pd.read_csv('data/trajectories/locations.csv')
    distance_matrix = np.load('data/trajectories/distance_matrix.npy')
    
    # Load results
    with open('results/day8_vs_day9_comparison.json') as f:
        comparison = json.load(f)
    
    with open('results/routing_statistics.json') as f:
        routing_stats = json.load(f)
    
    return {
        'fleet': fleet_df,
        'orders': orders_df,
        'locations': locations_df,
        'distance_matrix': distance_matrix,
        'comparison': comparison,
        'routing_stats': routing_stats
    }

# ============================================================================
# MAIN DASHBOARD
# ============================================================================

def main():
    st.title("🚚 Logistics Optimization Dashboard")
    st.markdown("Real-time vehicle tracking, order management, and KPI monitoring")
    
    # Load data
    data = load_data()
    fleet = data['fleet']
    orders = data['orders']
    locations = data['locations']
    comparison = data['comparison']
    routing_stats = data['routing_stats']
    
    # ======================================================================
    # SECTION 1: KPI SUMMARY
    # ======================================================================
    
    st.header("📊 Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_trucks = len(fleet)
        st.metric(
            label="🚛 Total Trucks",
            value=total_trucks,
            delta=f"{fleet['truck_type'].value_counts().index[0]}: {fleet['truck_type'].value_counts().values[0]}"
        )
    
    with col2:
        total_orders = len(orders)
        urgent_orders = len(orders[orders['urgency'] == 'urgent'])
        st.metric(
            label="📦 Total Orders",
            value=total_orders,
            delta=f"Urgent: {urgent_orders}"
        )
    
    with col3:
        baseline_cost = comparison['day8_baseline']['total_cost_usd']
        optimized_cost = comparison['day9_hungarian_optimal']['assignment_cost']
        cost_savings = ((baseline_cost - optimized_cost) / baseline_cost * 100)
        st.metric(
            label="💰 Cost Optimization",
            value=f"${optimized_cost:.0f}",
            delta=f"{cost_savings:.1f}% vs baseline"
        )
    
    with col4:
        total_distance = comparison['day9_hungarian_optimal']['total_distance_km']
        co2_emissions = total_distance * 0.12  # Rough estimate: kg CO2 per km
        st.metric(
            label="🌍 CO₂ Emissions",
            value=f"{co2_emissions:.0f} kg",
            delta="Optimized routes"
        )
    
    # ======================================================================
    # SECTION 2: FLEET STATUS
    # ======================================================================
    
    st.header("🚗 Fleet Status")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Vehicle type distribution
        fleet_types = fleet['truck_type'].value_counts()
        
        fig = px.pie(
            values=fleet_types.values,
            names=fleet_types.index,
            title="Fleet Composition by Type",
            hole=0.3
        )
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        # Utilization by truck type
        utilization_data = []
        for truck_type in fleet['truck_type'].unique():
            avg_util = fleet[fleet['truck_type'] == truck_type]['fuel_efficiency_lpl'].mean()
            utilization_data.append({
                'Type': truck_type,
                'Efficiency': avg_util
            })
        
        util_df = pd.DataFrame(utilization_data)
        
        fig = px.bar(
            util_df,
            x='Type',
            y='Efficiency',
            title="Fuel Efficiency by Truck Type",
            labels={'Efficiency': 'L/km', 'Type': 'Truck Type'},
            color='Type'
        )
        st.plotly_chart(fig, width='stretch')
    
    # Fleet table
    st.subheader("Fleet Details")
    
    fleet_display = fleet[[
        'truck_id', 'truck_type', 'capacity_tonnes',
        'fuel_efficiency_lpl', 'daily_operating_cost', 'status'
    ]].head(10)
    
    st.dataframe(fleet_display, width='stretch')
    
    # ======================================================================
    # SECTION 3: ORDERS OVERVIEW
    # ======================================================================
    
    st.header("📋 Orders Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Order quantity distribution
        quantity_stats = orders['quantity_tonnes'].describe()
        
        fig = go.Figure(data=[
            go.Box(
                y=orders['quantity_tonnes'],
                name='Order Quantity',
                boxmean='sd'
            )
        ])
        fig.update_layout(
            title="Order Quantity Distribution",
            yaxis_title="Quantity (tonnes)",
            height=400
        )
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        # Urgency breakdown
        urgency_counts = orders['urgency'].value_counts()
        
        fig = px.bar(
            x=urgency_counts.index,
            y=urgency_counts.values,
            title="Orders by Urgency",
            labels={'x': 'Urgency Level', 'y': 'Count'},
            color=urgency_counts.index
        )
        st.plotly_chart(fig, width='stretch')
    
    # Orders table
    st.subheader("Top Orders (by value)")
    
    orders_display = orders.nlargest(10, 'order_value_usd')[[
        'order_id', 'quantity_tonnes', 'urgency',
        'time_window_hours', 'order_value_usd', 'penalty_late_usd_per_hour'
    ]]
    
    st.dataframe(orders_display, width='stretch')
    
    # ======================================================================
    # SECTION 4: LOCATION MAP
    # ======================================================================
    
    st.header("🗺️ Location Network")
    
    # Create map visualization
    fig = go.Figure()
    
    # Add locations
    fig.add_trace(go.Scatter(
        x=locations['longitude'],
        y=locations['latitude'],
        mode='markers+text',
        marker=dict(
            size=12,
            color='blue',
            opacity=0.7
        ),
        text=locations['location_id'],
        textposition="top center",
        name='Locations'
    ))
    
    # Add plant as special marker
    plant = locations[locations['location_type'] == 'plant'].iloc[0]
    fig.add_trace(go.Scatter(
        x=[plant['longitude']],
        y=[plant['latitude']],
        mode='markers',
        marker=dict(size=20, color='red', symbol='star'),
        name='Cement Plant'
    ))
    
    fig.update_layout(
        title="Delivery Location Network",
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        height=500,
        hovermode='closest'
    )
    
    st.plotly_chart(fig, width='stretch')
    
    # ======================================================================
    # SECTION 5: OPTIMIZATION RESULTS
    # ======================================================================
    
    st.header("📈 Optimization Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Distance comparison
        metrics = ['Baseline', 'Optimized']
        distances = [
            comparison['day8_baseline']['total_distance_km'],
            comparison['day9_hungarian_optimal']['total_distance_km']
        ]
        
        fig = px.bar(
            x=metrics,
            y=distances,
            title="Total Distance: Baseline vs Optimized",
            labels={'y': 'Distance (km)', 'x': 'Scenario'},
            text=distances
        )
        fig.update_traces(texttemplate='%{text:.0f} km', textposition='outside')
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        # Cost comparison
        costs = [
            comparison['day8_baseline']['total_cost_usd'],
            comparison['day9_hungarian_optimal']['assignment_cost']
        ]
        
        fig = px.bar(
            x=metrics,
            y=costs,
            title="Total Cost: Baseline vs Optimized",
            labels={'y': 'Cost (USD)', 'x': 'Scenario'},
            text=costs
        )
        fig.update_traces(texttemplate='$%{text:.0f}', textposition='outside')
        st.plotly_chart(fig, width='stretch')
    
    # Improvement metrics
    st.subheader("Optimization Improvements")
    
    improvement_col1, improvement_col2 = st.columns(2)
    
    with improvement_col1:
        distance_improvement = comparison['improvement_potential']['distance_reduction_pct']
        st.metric(
            "Distance Reduction",
            f"{distance_improvement:.1f}%",
            "🎯 Target achieved"
        )
    
    with improvement_col2:
        cost_improvement = comparison['improvement_potential']['cost_reduction_pct']
        st.metric(
            "Cost Reduction",
            f"{cost_improvement:.1f}%",
            "💰 Money saved"
        )
    
    # ======================================================================
    # SECTION 6: ROUTING PERFORMANCE
    # ======================================================================
    
    st.header("🛣️ Routing Performance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            "Routes Optimized",
            routing_stats['total_routes'],
            "Using Dijkstra + A*"
        )
    
    with col2:
        st.metric(
            "Average Route Distance",
            f"{routing_stats['avg_dijkstra_dist']:.1f} km",
            "Baseline (Dijkstra)"
        )
    
    # Distance metrics
    st.subheader("Route Distance Metrics")
    
    route_metrics = pd.DataFrame({
        'Algorithm': ['Dijkstra', 'A*', 'Refined'],
        'Avg Distance (km)': [
            routing_stats['avg_dijkstra_dist'],
            routing_stats['avg_astar_dist'],
            routing_stats['avg_refined_dist']
        ]
    })
    
    fig = px.bar(
        route_metrics,
        x='Algorithm',
        y='Avg Distance (km)',
        title="Route Optimization by Stage",
        color='Algorithm'
    )
    st.plotly_chart(fig, width='stretch')
    
    # ======================================================================
    # SECTION 7: FOOTER
    # ======================================================================
    
    st.divider()
    
    st.markdown("""
    ### 📊 Dashboard Information
    
    **Data Sources:**
    - Fleet: 25 vehicles with varying capacity and efficiency
    - Orders: 180 daily deliveries
    - Locations: 50 delivery zones
    
    **Optimization Methods:**
    - Day 9: Hungarian Algorithm (optimal assignment)
    - Day 12: Hybrid Routing (Dijkstra + A* + 2-opt)
    - Surrogates: Fast ML models for time/fuel/CO₂
    
    **Next Steps:**
    - Day 14: Full system testing and validation
    - Week 3: Manufacturing + Logistics integration
    
    **Last Updated:** Today
    """)

if __name__ == '__main__':
    main()