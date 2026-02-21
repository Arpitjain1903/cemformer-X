# ============================================================================
# calculate_baselines.py - Week 2 Day 9
# ============================================================================
# Calculate baseline metrics and build Hungarian cost matrix

import numpy as np
import pandas as pd
import json
from pathlib import Path
from scipy.optimize import linear_sum_assignment

class BaselineCalculator:
    """Calculate baseline metrics and build cost matrix for optimization"""
    
    def __init__(self):
        """Initialize with paths and load data"""
        self.data_dir = Path('data/trajectories')
        self.results_dir = Path('results')
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        print("📂 Loading data from Day 8...")
        self.fleet_df = pd.read_csv(self.data_dir / 'fleet_data.csv')
        self.orders_df = pd.read_csv(self.data_dir / 'orders_data.csv')
        self.distance_matrix = np.load(self.data_dir / 'distance_matrix.npy')
        self.locations_df = pd.read_csv(self.data_dir / 'locations.csv')
        
        with open(self.data_dir.parent / 'baseline_metrics.json') as f:
            self.baseline_day8 = json.load(f)
        
        print("✅ Data loaded!")
        print(f"   Trucks: {len(self.fleet_df)}")
        print(f"   Orders: {len(self.orders_df)}")
    
    # ======================================================================
    # 1. COST MATRIX CALCULATION (Core of Day 9)
    # ======================================================================
    
    def build_cost_matrix(self):
        """
        Build Hungarian algorithm cost matrix
        
        This is THE KEY for optimization!
        
        Cost formula:
        cost[truck_i, order_j] = distance × urgency × fuel_efficiency + penalty
        
        Lower cost = better assignment
        Hungarian algorithm finds minimum cost matching
        """
        print("\n🔨 Building Hungarian Cost Matrix...")
        
        num_trucks = len(self.fleet_df)
        num_orders = len(self.orders_df)
        
        cost_matrix = np.zeros((num_trucks, num_orders))
        
        for truck_idx, (_, truck) in enumerate(self.fleet_df.iterrows()):
            truck_location = int(truck['current_location_id'])
            fuel_eff = truck['fuel_efficiency_lpl']
            
            for order_idx, (_, order) in enumerate(self.orders_df.iterrows()):
                order_destination = int(order['destination_location_id'])
                order_quantity = order['quantity_tonnes']
                urgency = order['urgency']
                
                # 1. DISTANCE COST
                distance = self.distance_matrix[truck_location, order_destination]
                
                # 2. URGENCY FACTOR
                # Urgent orders should be prioritized (lower cost = higher priority)
                urgency_factor = 0.8 if urgency == 'urgent' else 1.0
                
                # 3. FUEL EFFICIENCY IMPACT
                # More efficient trucks get lower cost (preferred)
                efficiency_factor = fuel_eff
                
                # 4. CAPACITY CHECK
                truck_capacity = truck['capacity_tonnes']
                if order_quantity > truck_capacity:
                    # Physically impossible - very high cost
                    cost_matrix[truck_idx, order_idx] = 999999
                    continue
                
                # 5. LOAD UTILIZATION BONUS
                # More full trucks are better (lower cost)
                utilization = order_quantity / truck_capacity
                utilization_penalty = 1.0 - (0.2 * utilization)  # Max -20% bonus
                
                # 6. TIME WINDOW PENALTY
                time_window = order['time_window_hours']
                time_penalty = max(1.0, 2.0 - (time_window / 10))  # Tighter = higher cost
                
                # FINAL COST
                cost = (distance * urgency_factor * efficiency_factor * 
                       utilization_penalty * time_penalty)
                
                cost_matrix[truck_idx, order_idx] = cost
        
        print(f"✅ Cost matrix built: {cost_matrix.shape}")
        print(f"   Min cost: {np.min(cost_matrix[cost_matrix < 999999]):.2f}")
        print(f"   Max cost: {np.max(cost_matrix[cost_matrix < 999999]):.2f}")
        print(f"   Mean cost: {np.mean(cost_matrix[cost_matrix < 999999]):.2f}")
        
        return cost_matrix
    
    # ======================================================================
    # 2. HUNGARIAN ALGORITHM - OPTIMAL ASSIGNMENT
    # ======================================================================
    
    def solve_hungarian(self, cost_matrix):
        """
        Solve Hungarian algorithm
        
        Input: Cost matrix [trucks × orders]
        Output: Optimal assignment (truck_idx → order_idx)
        
        This gives us the BEST possible assignment for comparison
        """
        print("\n🔍 Solving Hungarian Algorithm...")
        
        # Handle case where more orders than trucks
        # Some orders won't be assigned
        num_trucks = cost_matrix.shape[0]
        num_orders = cost_matrix.shape[1]
        
        if num_orders > num_trucks:
            # Pad with zero-cost rows (trucks can handle 2-3 orders)
            padded_cost = np.vstack([
                cost_matrix,
                np.zeros((num_orders - num_trucks, num_orders))
            ])
        else:
            padded_cost = cost_matrix
        
        # Solve
        truck_indices, order_indices = linear_sum_assignment(padded_cost)
        
        # Extract actual assignments (ignore padding)
        assignment = {}
        total_cost = 0
        for truck_idx, order_idx in zip(truck_indices, order_indices):
            if truck_idx < num_trucks:  # Only real trucks
                assignment[order_idx] = truck_idx
                total_cost += cost_matrix[truck_idx, order_idx]
        
        print(f"✅ Hungarian solved!")
        print(f"   Assignments: {len(assignment)}")
        print(f"   Total cost: {total_cost:.2f}")
        
        return assignment, total_cost
    
    # ======================================================================
    # 3. CALCULATE DETAILED METRICS
    # ======================================================================
    
    def calculate_metrics(self, assignment, cost_matrix):
        """
        Calculate detailed logistics metrics for the optimal assignment
        """
        print("\n📊 Calculating detailed metrics...")
        
        total_distance = 0
        total_fuel = 0
        total_time = 0
        total_cost = 0
        assigned_orders = 0
        unassigned_orders = 0
        
        # Track per-truck metrics
        truck_distances = {i: 0 for i in range(len(self.fleet_df))}
        truck_loads = {i: 0 for i in range(len(self.fleet_df))}
        
        for order_idx, truck_idx in assignment.items():
            assigned_orders += 1
            
            truck = self.fleet_df.iloc[truck_idx]
            order = self.orders_df.iloc[order_idx]
            
            truck_location = int(truck['current_location_id'])
            order_destination = int(order['destination_location_id'])
            
            # Metrics
            distance = self.distance_matrix[truck_location, order_destination]
            fuel = distance * truck['fuel_efficiency_lpl']
            time = distance / truck['average_speed_kmh']
            cost = cost_matrix[truck_idx, order_idx]
            
            total_distance += distance
            total_fuel += fuel
            total_time += time
            total_cost += cost
            
            truck_distances[truck_idx] += distance
            truck_loads[truck_idx] += order['quantity_tonnes']
        
        unassigned_orders = len(self.orders_df) - assigned_orders
        
        # Calculate empty mileage (simplified)
        total_fleet_capacity = self.fleet_df['capacity_tonnes'].sum()
        total_loaded = sum(truck_loads.values())
        empty_mileage_pct = (1 - (total_loaded / (total_fleet_capacity + 0.001))) * 100
        
        metrics = {
            'assignments': int(assigned_orders),
            'unassigned_orders': int(unassigned_orders),
            'total_distance_km': float(total_distance),
            'total_fuel_litres': float(total_fuel),
            'total_time_hours': float(total_time),
            'assignment_cost': float(total_cost),
            'avg_distance_per_order': float(total_distance / (assigned_orders + 0.001)),
            'empty_mileage_pct': float(empty_mileage_pct),
            'truck_utilization_pct': float((total_loaded / total_fleet_capacity) * 100)
        }
        
        print(f"✅ Metrics calculated!")
        print(f"   Assigned: {metrics['assignments']}/{len(self.orders_df)}")
        print(f"   Total distance: {metrics['total_distance_km']:.0f} km")
        print(f"   Total cost: ${metrics['assignment_cost']:.0f}")
        print(f"   Empty mileage: {metrics['empty_mileage_pct']:.1f}%")
        print(f"   Utilization: {metrics['truck_utilization_pct']:.1f}%")
        
        return metrics
    
    # ======================================================================
    # 4. SAVE RESULTS
    # ======================================================================
    
    def save_results(self, cost_matrix, assignment, metrics):
        """Save all Day 9 results"""
        print("\n💾 Saving results...")
        
        # Save cost matrix
        cost_matrix_path = self.results_dir / 'cost_matrix.npy'
        np.save(cost_matrix_path, cost_matrix)
        print(f"✅ Saved: {cost_matrix_path}")
        
        # Save assignment
        assignment_path = self.results_dir / 'optimal_assignment.json'
        with open(assignment_path, 'w') as f:
            json.dump({str(k): int(v) for k, v in assignment.items()}, f, indent=2)
        print(f"✅ Saved: {assignment_path}")
        
        # Save metrics
        metrics_path = self.results_dir / 'baseline_logistics_metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"✅ Saved: {metrics_path}")
        
        # Save comparison
        comparison = {
            'day8_baseline': self.baseline_day8,
            'day9_hungarian_optimal': metrics,
            'improvement_potential': {
                'distance_reduction_pct': float(
                    (self.baseline_day8['total_distance_km'] - metrics['total_distance_km']) / 
                    self.baseline_day8['total_distance_km'] * 100
                ),
                'cost_reduction_pct': float(
                    (self.baseline_day8['total_cost_usd'] - metrics['assignment_cost']) /
                    self.baseline_day8['total_cost_usd'] * 100
                )
            }
        }
        
        comparison_path = self.results_dir / 'day8_vs_day9_comparison.json'
        with open(comparison_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        print(f"✅ Saved: {comparison_path}")
    
    # ======================================================================
    # 5. PRINT SUMMARY
    # ======================================================================
    
    def print_summary(self, cost_matrix, metrics):
        """Print comprehensive summary"""
        
        print("\n" + "="*60)
        print("✅ DAY 9 COMPLETE: BASELINES & COST MATRIX!")
        print("="*60)
        
        print(f"\n🔨 HUNGARIAN COST MATRIX:")
        print(f"   Shape: {cost_matrix.shape} (trucks × orders)")
        print(f"   Cost range: {np.min(cost_matrix[cost_matrix<999999]):.2f} - {np.max(cost_matrix[cost_matrix<999999]):.2f}")
        
        print(f"\n📊 OPTIMAL ASSIGNMENT METRICS:")
        print(f"   Assigned orders: {metrics['assignments']}/{len(self.orders_df)}")
        print(f"   Total distance: {metrics['total_distance_km']:.0f} km")
        print(f"   Total fuel: {metrics['total_fuel_litres']:.0f} L")
        print(f"   Total cost: ${metrics['assignment_cost']:.0f}")
        print(f"   Empty mileage: {metrics['empty_mileage_pct']:.1f}%")
        print(f"   Truck utilization: {metrics['truck_utilization_pct']:.1f}%")
        
        print(f"\n🎯 BASELINE vs HUNGARIAN:")
        print(f"   Distance: {self.baseline_day8['total_distance_km']:.0f} → {metrics['total_distance_km']:.0f} km")
        improvement = (self.baseline_day8['total_distance_km'] - metrics['total_distance_km']) / self.baseline_day8['total_distance_km'] * 100
        print(f"   Improvement: {improvement:.1f}% reduction possible!")
        
        print(f"\n📁 FILES SAVED:")
        print(f"   ✅ cost_matrix.npy")
        print(f"   ✅ optimal_assignment.json")
        print(f"   ✅ baseline_logistics_metrics.json")
        print(f"   ✅ day8_vs_day9_comparison.json")
        
        print("\n" + "="*60)
        print("🎯 NEXT STEP: Day 10 - Train Surrogate Models")
        print("="*60)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    print("🚀 WEEK 2 DAY 9: BASELINE METRICS & HUNGARIAN COST MATRIX")
    print("="*60)
    
    calculator = BaselineCalculator()
    
    # Build cost matrix
    cost_matrix = calculator.build_cost_matrix()
    
    # Solve Hungarian
    assignment, cost = calculator.solve_hungarian(cost_matrix)
    
    # Calculate metrics
    metrics = calculator.calculate_metrics(assignment, cost_matrix)
    
    # Save results
    calculator.save_results(cost_matrix, assignment, metrics)
    
    # Print summary
    calculator.print_summary(cost_matrix, metrics)
    
    print("\n✅ Day 9 Complete! Ready for Day 10.")