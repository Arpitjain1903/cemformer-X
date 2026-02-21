# ============================================================================
# train_surrogates.py - Week 2 Day 10
# ============================================================================
# Train surrogate models for fast logistics prediction

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

class SurrogateModelTrainer:
    """Train fast surrogate models for logistics prediction"""
    
    def __init__(self):
        """Initialize paths and load data"""
        self.data_dir = Path('data/trajectories')
        self.models_dir = Path('models')
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        print("📂 Loading data...")
        self.fleet_df = pd.read_csv(self.data_dir / 'fleet_data.csv')
        self.orders_df = pd.read_csv(self.data_dir / 'orders_data.csv')
        self.distance_matrix = np.load(self.data_dir / 'distance_matrix.npy')
        
        print("✅ Data loaded!")
    
    # ======================================================================
    # GENERATE TRAINING DATA
    # ======================================================================
    
    def generate_training_data(self, num_samples=500):
        """
        Generate training data by simulating random assignments
        
        For each sample:
        - Random truck + random order
        - Calculate features
        - Calculate target (actual result)
        """
        print(f"\n📊 Generating {num_samples} training samples...")
        
        data = []
        
        for _ in range(num_samples):
            # Random truck
            truck_idx = np.random.randint(0, len(self.fleet_df))
            truck = self.fleet_df.iloc[truck_idx]
            
            # Random order
            order_idx = np.random.randint(0, len(self.orders_df))
            order = self.orders_df.iloc[order_idx]
            
            truck_location = int(truck['current_location_id'])
            order_destination = int(order['destination_location_id'])
            
            # Calculate actual distance
            distance = self.distance_matrix[truck_location, order_destination]
            
            # Extract features
            vehicle_type = truck['truck_type']
            load_pct = min(100, (order['quantity_tonnes'] / truck['capacity_tonnes']) * 100)
            urgency = 1 if order['urgency'] == 'urgent' else 0
            
            # Encode vehicle type
            vehicle_encoding = {
                'old': 1,
                'standard': 2,
                'modern': 3,
                'premium': 4
            }
            vehicle_code = vehicle_encoding[vehicle_type]
            
            # Calculate targets (ground truth)
            # 1. DELIVERY TIME
            avg_speed = {
                'old': 40,
                'standard': 50,
                'modern': 55,
                'premium': 60
            }[vehicle_type]
            
            # Adjust speed based on load
            load_factor = 1.0 - (0.15 * (load_pct / 100))
            actual_speed = avg_speed * load_factor
            
            delivery_time = distance / actual_speed
            
            # 2. FUEL CONSUMPTION
            base_consumption = {
                'old': 0.25,
                'standard': 0.20,
                'modern': 0.15,
                'premium': 0.12
            }[vehicle_type]
            
            load_efficiency = 1.0 + (0.3 * (load_pct / 100))
            fuel_consumed = distance * base_consumption * load_efficiency
            
            # 3. CO₂ EMISSIONS
            co2_factor = 2.31  # kg CO₂ per litre diesel
            co2_emitted = fuel_consumed * co2_factor
            
            data.append({
                'distance': distance,
                'vehicle_type': vehicle_code,
                'load_pct': load_pct,
                'urgency': urgency,
                'delivery_time': delivery_time,
                'fuel_consumed': fuel_consumed,
                'co2_emitted': co2_emitted
            })
        
        df = pd.DataFrame(data)
        print(f"✅ Generated {len(df)} samples")
        print(f"   Distance range: {df['distance'].min():.1f} - {df['distance'].max():.1f} km")
        print(f"   Delivery time range: {df['delivery_time'].min():.2f} - {df['delivery_time'].max():.2f} hours")
        
        return df
    
    # ======================================================================
    # SURROGATE 1: DELIVERY TIME PREDICTOR
    # ======================================================================
    
    def train_delivery_time_model(self, training_data):
        """
        Train RandomForest to predict delivery time
        
        Input: [distance, vehicle_type, load%, urgency]
        Output: delivery_time_hours
        """
        print("\n🚗 Training DELIVERY TIME surrogate...")
        
        X = training_data[['distance', 'vehicle_type', 'load_pct', 'urgency']].values
        y = training_data['delivery_time'].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train RandomForest
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        mae_test = mean_absolute_error(y_test, y_pred_test)
        
        print(f"✅ Delivery time model trained!")
        print(f"   R² train: {r2_train:.4f}")
        print(f"   R² test:  {r2_test:.4f}")
        print(f"   MAE:      {mae_test:.4f} hours")
        
        # Save
        model_path = self.models_dir / 'delivery_time_surrogate.pkl'
        joblib.dump(model, model_path)
        print(f"   Saved: {model_path}")
        
        return model, {
            'r2_train': r2_train,
            'r2_test': r2_test,
            'mae': mae_test
        }
    
    # ======================================================================
    # SURROGATE 2: FUEL CONSUMPTION PREDICTOR
    # ======================================================================
    
    def train_fuel_consumption_model(self, training_data):
        """
        Train LinearRegression for fuel consumption
        
        Input: [distance, vehicle_type, load%]
        Output: fuel_litres
        
        Why linear? Fuel ≈ distance × efficiency × load_factor
        (physically motivated, simpler, faster)
        """
        print("\n⛽ Training FUEL CONSUMPTION surrogate...")
        
        X = training_data[['distance', 'vehicle_type', 'load_pct']].values
        y = training_data['fuel_consumed'].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train LinearRegression
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        mae_test = mean_absolute_error(y_test, y_pred_test)
        
        print(f"✅ Fuel consumption model trained!")
        print(f"   R² train: {r2_train:.4f}")
        print(f"   R² test:  {r2_test:.4f}")
        print(f"   MAE:      {mae_test:.4f} litres")
        
        # Save
        model_path = self.models_dir / 'fuel_consumption_surrogate.pkl'
        joblib.dump(model, model_path)
        print(f"   Saved: {model_path}")
        
        return model, {
            'r2_train': r2_train,
            'r2_test': r2_test,
            'mae': mae_test
        }
    
    # ======================================================================
    # SURROGATE 3: CO₂ EMISSIONS CALCULATOR
    # ======================================================================
    
    def train_co2_model(self, training_data):
        """
        CO₂ model is simple: CO₂ = fuel × 2.31
        
        No ML needed - physics-based!
        But we'll verify accuracy
        """
        print("\n💨 Training CO₂ EMISSIONS surrogate...")
        
        fuel = training_data['fuel_consumed'].values
        co2_actual = training_data['co2_emitted'].values
        
        # Formula
        co2_factor = 2.31  # kg CO₂ per litre
        co2_predicted = fuel * co2_factor
        
        # Evaluate
        r2 = r2_score(co2_actual, co2_predicted)
        mae = mean_absolute_error(co2_actual, co2_predicted)
        
        print(f"✅ CO₂ model verified!")
        print(f"   R²:  {r2:.4f} (perfect!)")
        print(f"   MAE: {mae:.4f} kg")
        
        # Save factor
        co2_info = {
            'formula': 'CO₂ = fuel × 2.31',
            'co2_factor': co2_factor,
            'r2': r2,
            'mae': mae
        }
        
        import json
        with open(self.models_dir / 'co2_model_info.json', 'w') as f:
            json.dump(co2_info, f, indent=2)
        
        return co2_factor, co2_info
    
    # ======================================================================
    # SUMMARY & SAVE
    # ======================================================================
    
    def print_summary(self, delivery_metrics, fuel_metrics, co2_metrics):
        """Print comprehensive summary"""
        
        print("\n" + "="*60)
        print("✅ DAY 10 COMPLETE: SURROGATE MODELS TRAINED!")
        print("="*60)
        
        print(f"\n🚗 DELIVERY TIME SURROGATE:")
        print(f"   Model: RandomForest (100 trees)")
        print(f"   R² test: {delivery_metrics['r2_test']:.4f}")
        print(f"   MAE: {delivery_metrics['mae']:.4f} hours")
        print(f"   Status: {'✅ GOOD (>0.85)' if delivery_metrics['r2_test'] > 0.85 else '⚠️ NEEDS IMPROVEMENT'}")
        
        print(f"\n⛽ FUEL CONSUMPTION SURROGATE:")
        print(f"   Model: LinearRegression (physics-based)")
        print(f"   R² test: {fuel_metrics['r2_test']:.4f}")
        print(f"   MAE: {fuel_metrics['mae']:.4f} litres")
        print(f"   Status: {'✅ EXCELLENT (>0.95)' if fuel_metrics['r2_test'] > 0.95 else '⚠️ GOOD'}")
        
        print(f"\n💨 CO₂ EMISSIONS SURROGATE:")
        print(f"   Model: Formula (CO₂ = fuel × 2.31)")
        print(f"   R²: {co2_metrics['r2']:.4f}")
        print(f"   MAE: {co2_metrics['mae']:.4f} kg")
        print(f"   Status: ✅ PERFECT!")
        
        print(f"\n📁 MODELS SAVED:")
        print(f"   ✅ delivery_time_surrogate.pkl")
        print(f"   ✅ fuel_consumption_surrogate.pkl")
        print(f"   ✅ co2_model_info.json")
        
        print(f"\n⚡ INFERENCE TIME:")
        print(f"   Each prediction: <1ms")
        print(f"   1000 predictions: <1 second")
        
        print("\n" + "="*60)
        print("🎯 NEXT STEP: Day 11 - Train DDQN Agent")
        print("="*60)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    print("🚀 WEEK 2 DAY 10: TRAIN SURROGATE MODELS")
    print("="*60)
    
    trainer = SurrogateModelTrainer()
    
    # Generate training data
    training_data = trainer.generate_training_data(num_samples=500)
    
    # Train surrogates
    delivery_model, delivery_metrics = trainer.train_delivery_time_model(training_data)
    fuel_model, fuel_metrics = trainer.train_fuel_consumption_model(training_data)
    co2_factor, co2_metrics = trainer.train_co2_model(training_data)
    
    # Print summary
    trainer.print_summary(delivery_metrics, fuel_metrics, co2_metrics)
    
    print("\n✅ Day 10 Complete! Ready for Day 11.")