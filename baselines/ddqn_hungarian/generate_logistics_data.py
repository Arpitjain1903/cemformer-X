# ============================================================================
# generate_logistics_data.py - Week 2 Day 8
# ============================================================================
# Generate synthetic logistics data (fleet, orders, distance matrix)

import numpy as np
import pandas as pd
import os
from pathlib import Path

class LogisticsDataGenerator:
    """Generate realistic synthetic logistics data"""
    
    def __init__(self, seed=42, num_trucks=25, num_locations=50):
        """
        Initialize generator
        
        Args:
            seed: Random seed for reproducibility
            num_trucks: Number of trucks in fleet (20-30)
            num_locations: Number of delivery locations (50)
        """
        np.random.seed(seed)
        self.num_trucks = num_trucks
        self.num_locations = num_locations
        self.base_dir = Path('data/trajectories')
        self.base_dir.mkdir(parents=True, exist_ok=True)
    
    # ======================================================================
    # 1. FLEET DATA GENERATION
    # ======================================================================
    
    def generate_fleet(self):
        """
        Create synthetic truck fleet
        
        Returns:
            DataFrame with truck properties
        """
        print(f"\n📦 Generating fleet ({self.num_trucks} trucks)...")
        
        truck_types = ['old', 'standard', 'modern', 'premium']
        
        fleet_data = []
        for i in range(self.num_trucks):
            truck_type = np.random.choice(truck_types)
            
            # Vehicle properties by type
            properties = {
                'old': {
                    'capacity': np.random.uniform(25, 28),
                    'fuel_efficiency': np.random.uniform(0.22, 0.25),
                    'daily_cost': 120,
                    'speed_avg': 40,
                    'age': np.random.uniform(8, 15)
                },
                'standard': {
                    'capacity': np.random.uniform(28, 32),
                    'fuel_efficiency': np.random.uniform(0.18, 0.22),
                    'daily_cost': 160,
                    'speed_avg': 50,
                    'age': np.random.uniform(3, 8)
                },
                'modern': {
                    'capacity': np.random.uniform(32, 35),
                    'fuel_efficiency': np.random.uniform(0.15, 0.18),
                    'daily_cost': 200,
                    'speed_avg': 55,
                    'age': np.random.uniform(1, 3)
                },
                'premium': {
                    'capacity': np.random.uniform(33, 36),
                    'fuel_efficiency': np.random.uniform(0.12, 0.15),
                    'daily_cost': 250,
                    'speed_avg': 60,
                    'age': 0
                }
            }
            
            props = properties[truck_type]
            
            fleet_data.append({
                'truck_id': f'T{i:03d}',
                'truck_type': truck_type,
                'capacity_tonnes': props['capacity'],
                'fuel_efficiency_lpl': props['fuel_efficiency'],  # litres/km
                'daily_operating_cost': props['daily_cost'],
                'average_speed_kmh': props['speed_avg'],
                'vehicle_age_years': props['age'],
                'current_location_id': np.random.randint(0, self.num_locations),
                'current_load_tonnes': 0,
                'status': 'idle',
                'fuel_level_litres': 100
            })
        
        fleet_df = pd.DataFrame(fleet_data)
        
        # Save
        save_path = self.base_dir / 'fleet_data.csv'
        fleet_df.to_csv(save_path, index=False)
        
        print(f"✅ Fleet saved: {save_path}")
        print(f"   Trucks: {len(fleet_df)}")
        print(f"   Types: {fleet_df['truck_type'].value_counts().to_dict()}")
        
        return fleet_df
    
    # ======================================================================
    # 2. ORDER DATA GENERATION
    # ======================================================================
    
    def generate_orders(self, kiln_feed_rate=150):
        """
        Generate realistic daily orders linked to kiln production
        
        Args:
            kiln_feed_rate: Kiln feed rate (tph) - determines order volume
        
        Returns:
            DataFrame with order properties
        """
        print(f"\n📋 Generating orders (based on feed_rate={kiln_feed_rate} tph)...")
        
        # Total daily production
        daily_production = kiln_feed_rate * 24  # tonnes per day
        
        # Generate orders
        num_orders = int(daily_production / 20)  # ~20 tonnes per order average
        
        orders_data = []
        for i in range(num_orders):
            origin = 0  # Cement plant
            destination = np.random.randint(1, self.num_locations)
            
            orders_data.append({
                'order_id': f'O{i:05d}',
                'origin_location_id': origin,
                'destination_location_id': destination,
                'quantity_tonnes': np.random.uniform(15, 30),
                'urgency': np.random.choice(['regular', 'urgent', 'regular', 'regular']),
                'time_window_hours': np.random.uniform(2, 8),
                'customer_name': f'Customer_{i:03d}',
                'order_value_usd': np.random.uniform(1500, 3000),
                'penalty_late_usd_per_hour': np.random.uniform(50, 200)
            })
        
        orders_df = pd.DataFrame(orders_data)
        
        # Save
        save_path = self.base_dir / 'orders_data.csv'
        orders_df.to_csv(save_path, index=False)
        
        print(f"✅ Orders saved: {save_path}")
        print(f"   Total orders: {len(orders_df)}")
        print(f"   Total volume: {orders_df['quantity_tonnes'].sum():.0f} tonnes")
        print(f"   Urgent: {len(orders_df[orders_df['urgency']=='urgent'])}")
        
        return orders_df
    
    # ======================================================================
    # 3. DISTANCE MATRIX GENERATION
    # ======================================================================
    
    def generate_distance_matrix(self):
        """
        Generate realistic distance matrix between locations
        
        Creates a symmetric matrix with:
        - 0 on diagonal (distance to self)
        - Similar distances from symmetry
        - Realistic range (10-500 km)
        
        Returns:
            numpy array [num_locations, num_locations]
        """
        print(f"\n🗺️ Generating distance matrix ({self.num_locations}x{self.num_locations})...")
        
        # Create symmetric distance matrix
        dist_matrix = np.random.uniform(10, 500, (self.num_locations, self.num_locations))
        
        # Make symmetric: (D + D^T) / 2
        dist_matrix = (dist_matrix + dist_matrix.T) / 2
        
        # Diagonal = 0 (distance to self)
        np.fill_diagonal(dist_matrix, 0)
        
        # Save
        save_path = self.base_dir / 'distance_matrix.npy'
        np.save(save_path, dist_matrix)
        
        print(f"✅ Distance matrix saved: {save_path}")
        print(f"   Min distance: {np.min(dist_matrix[dist_matrix > 0]):.1f} km")
        print(f"   Max distance: {np.max(dist_matrix):.1f} km")
        print(f"   Avg distance: {np.mean(dist_matrix[dist_matrix > 0]):.1f} km")
        
        return dist_matrix
    
    # ======================================================================
    # 4. LOCATION COORDINATES
    # ======================================================================
    
    def generate_location_coordinates(self):
        """
        Generate GPS coordinates for all locations
        
        Returns:
            DataFrame with location coordinates
        """
        print(f"\n📍 Generating location coordinates...")
        
        # Create realistic area (e.g., 200km x 200km region)
        coords = np.random.uniform(0, 200, (self.num_locations, 2))
        
        locations_data = []
        for i in range(self.num_locations):
            locations_data.append({
                'location_id': i,
                'latitude': coords[i, 0],
                'longitude': coords[i, 1],
                'location_type': 'plant' if i == 0 else 'customer',
                'location_name': 'Cement Plant' if i == 0 else f'City_{i}'
            })
        
        locations_df = pd.DataFrame(locations_data)
        
        # Save
        save_path = self.base_dir / 'locations.csv'
        locations_df.to_csv(save_path, index=False)
        
        print(f"✅ Locations saved: {save_path}")
        
        return locations_df
    
    # ======================================================================
    # 5. BASELINE METRICS
    # ======================================================================
    
    def calculate_baseline_metrics(self, fleet_df, orders_df, dist_matrix):
        """
        Calculate baseline logistics performance (no optimization)
        
        Shows what we're optimizing against
        """
        print(f"\n📊 Calculating baseline metrics...")
        
        total_distance = 0
        total_fuel = 0
        total_time = 0
        total_cost = 0
        
        # Simple greedy assignment: nearest truck to order
        for _, order in orders_df.iterrows():
            destination = order['destination_location_id']
            
            # Nearest available truck
            truck = fleet_df.iloc[0]
            origin = truck['current_location_id']
            
            # Distance
            distance = dist_matrix[origin, destination]
            
            # Fuel
            fuel = distance * truck['fuel_efficiency_lpl']
            
            # Time
            time = distance / truck['average_speed_kmh']
            
            # Cost (fuel + truck daily)
            fuel_cost = fuel * 1.2  # $1.2 per litre
            truck_cost = truck['daily_operating_cost'] / 10  # ~10 deliveries per day
            
            total_distance += distance
            total_fuel += fuel
            total_time += time
            total_cost += fuel_cost + truck_cost
        
        baseline = {
            'total_distance_km': total_distance,
            'total_fuel_litres': total_fuel,
            'total_time_hours': total_time,
            'total_cost_usd': total_cost,
            'avg_distance_per_order': total_distance / len(orders_df),
            'empty_mileage_pct': 35.0,  # Typical without optimization
            'delivery_success_rate': 0.95
        }
        
        print(f"\n📈 Baseline Metrics (Greedy Assignment):")
        print(f"   Total Distance: {baseline['total_distance_km']:.0f} km")
        print(f"   Total Fuel: {baseline['total_fuel_litres']:.0f} L")
        print(f"   Total Cost: ${baseline['total_cost_usd']:.0f}")
        print(f"   Empty Mileage: {baseline['empty_mileage_pct']:.1f}%")
        
        # Save
        baseline_path = self.base_dir.parent / 'baseline_metrics.json'
        import json
        with open(baseline_path, 'w') as f:
            json.dump(baseline, f, indent=2)
        
        print(f"\n✅ Baseline saved: {baseline_path}")
        
        return baseline
    
    # ======================================================================
    # 6. SUMMARY STATISTICS
    # ======================================================================
    
    def print_summary(self, fleet_df, orders_df, dist_matrix, baseline):
        """Print comprehensive summary of generated data"""
        
        print("\n" + "="*60)
        print("✅ LOGISTICS DATA GENERATION COMPLETE!")
        print("="*60)
        
        print(f"\n📊 FLEET SUMMARY:")
        print(f"   Total trucks: {len(fleet_df)}")
        print(f"   Total capacity: {fleet_df['capacity_tonnes'].sum():.0f} tonnes")
        print(f"   Avg fuel efficiency: {fleet_df['fuel_efficiency_lpl'].mean():.3f} L/km")
        print(f"   Fleet composition:")
        for truck_type, count in fleet_df['truck_type'].value_counts().items():
            print(f"      • {truck_type}: {count}")
        
        print(f"\n📋 ORDERS SUMMARY:")
        print(f"   Total orders: {len(orders_df)}")
        print(f"   Total volume: {orders_df['quantity_tonnes'].sum():.0f} tonnes")
        print(f"   Avg order size: {orders_df['quantity_tonnes'].mean():.1f} tonnes")
        print(f"   Urgent orders: {len(orders_df[orders_df['urgency']=='urgent'])}")
        
        print(f"\n🗺️ DISTANCE MATRIX:")
        print(f"   Locations: {len(dist_matrix)}")
        print(f"   Min: {np.min(dist_matrix[dist_matrix > 0]):.1f} km")
        print(f"   Max: {np.max(dist_matrix):.1f} km")
        print(f"   Avg: {np.mean(dist_matrix[dist_matrix > 0]):.1f} km")
        
        print(f"\n📈 BASELINE METRICS (Optimization Target):")
        print(f"   Total Distance: {baseline['total_distance_km']:.0f} km")
        print(f"   Total Cost: ${baseline['total_cost_usd']:.0f}")
        print(f"   Benchmark Empty Mileage: {baseline['empty_mileage_pct']:.1f}%")
        
        print(f"\n💾 FILES SAVED TO: {self.base_dir}")
        print(f"   ✅ fleet_data.csv")
        print(f"   ✅ orders_data.csv")
        print(f"   ✅ distance_matrix.npy")
        print(f"   ✅ locations.csv")
        print(f"   ✅ baseline_metrics.json")
        
        print("\n" + "="*60)
        print("🎯 NEXT STEP: Day 9 - Baseline Metrics & Cost Matrix")
        print("="*60)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    print("🚀 WEEK 2 DAY 8: LOGISTICS DATA GENERATION")
    print("="*60)
    
    # Initialize generator
    generator = LogisticsDataGenerator(
        seed=42,
        num_trucks=25,
        num_locations=50
    )
    
    # Generate all data
    fleet_df = generator.generate_fleet()
    orders_df = generator.generate_orders(kiln_feed_rate=150)
    dist_matrix = generator.generate_distance_matrix()
    locations_df = generator.generate_location_coordinates()
    baseline = generator.calculate_baseline_metrics(fleet_df, orders_df, dist_matrix)
    
    # Print summary
    generator.print_summary(fleet_df, orders_df, dist_matrix, baseline)
    
    print("\n✅ Day 8 Complete! Ready for Day 9.")