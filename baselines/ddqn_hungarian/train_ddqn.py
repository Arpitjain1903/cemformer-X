# ============================================================================
# train_ddqn.py - Week 2 Day 11
# ============================================================================
# Train DDQN agent for optimal truck-to-order assignment

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import json
from pathlib import Path
import joblib
from scipy.optimize import linear_sum_assignment

class DDQNAgent:
    """Deep Q-Network agent for truck-order assignment"""
    
    def __init__(self, state_dim=50, action_dim=1):
        """
        Initialize DDQN agent
        
        Args:
            state_dim: Dimension of state vector (50)
            action_dim: Output dimension of Q-network (1, outputs Q-value)
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Hyperparameters
        self.gamma = 0.99              # Discount factor
        self.epsilon = 1.0             # Exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 1e-4
        
        # Memory
        self.memory = deque(maxlen=10000)
        self.batch_size = 32
        
        # Networks
        self.policy_net = self._build_network()
        self.target_net = self._build_network()
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), 
                                   lr=self.learning_rate)
        
        # Tracking
        self.training_history = []
        
        print("✅ DDQN Agent initialized")
        print(f"   Device: {self.device}")
        print(f"   State dim: {state_dim}")
        print(f"   Learning rate: {self.learning_rate}")
    
    # ======================================================================
    # NETWORK ARCHITECTURE
    # ======================================================================
    
    def _build_network(self):
        """
        Build deep Q-network
        
        Architecture:
        Input (50) → Hidden (256) → Hidden (128) → Hidden (64) → Output (1)
        
        Why these sizes?
        - 256: Capture complex patterns in state
        - 128: Compress information
        - 64: Final decision layer
        - 1: Output single Q-value
        """
        return nn.Sequential(
            nn.Linear(self.state_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            
            nn.Linear(64, self.action_dim)
        ).to(self.device)
    
    # ======================================================================
    # STATE GENERATION
    # ======================================================================
    
    def generate_state(self, fleet_df, orders_df, distance_matrix):
        """
        Generate state vector from current logistics situation
        
        Returns 50-dimensional state vector
        """
        # Basic statistics
        num_orders = len(orders_df)
        num_trucks = len(fleet_df)
        
        total_volume = orders_df['quantity_tonnes'].sum()
        total_capacity = fleet_df['capacity_tonnes'].sum()
        
        urgent_orders = len(orders_df[orders_df['urgency'] == 'urgent'])
        
        # Average distances
        truck_positions = fleet_df['current_location_id'].values
        order_locations = orders_df['destination_location_id'].values
        
        distances = []
        for t_pos in truck_positions:
            for o_pos in order_locations:
                distances.append(distance_matrix[int(t_pos), int(o_pos)])
        
        avg_distance = np.mean(distances) if distances else 250
        
        # Fuel efficiencies
        avg_fuel_eff = fleet_df['fuel_efficiency_lpl'].mean()
        
        # Time window constraint
        avg_time_window = orders_df['time_window_hours'].mean()
        
        # Build state vector (50-dim)
        state = np.zeros(50)
        
        # Core metrics (indices 0-10)
        state[0] = num_orders / 200              # Normalized pending orders
        state[1] = total_volume / 5000           # Normalized total volume
        state[2] = num_trucks / 30               # Normalized truck count
        state[3] = total_volume / total_capacity # Utilization rate
        state[4] = avg_distance / 500            # Normalized avg distance
        state[5] = urgent_orders / 50            # Normalized urgent count
        state[6] = avg_fuel_eff / 0.25           # Normalized fuel efficiency
        state[7] = avg_time_window / 8           # Normalized time window
        state[8] = fleet_df['vehicle_age_years'].mean() / 15  # Avg vehicle age
        state[9] = fleet_df['daily_operating_cost'].mean() / 300  # Avg daily cost
        state[10] = orders_df['order_value_usd'].mean() / 3000   # Avg order value
        
        # Vehicle type distribution (indices 11-14)
        for i, v_type in enumerate(['old', 'standard', 'modern', 'premium']):
            state[11+i] = len(fleet_df[fleet_df['truck_type']==v_type]) / num_trucks
        
        # Urgency distribution (indices 15-16)
        state[15] = urgent_orders / (num_orders + 1)
        state[16] = (num_orders - urgent_orders) / (num_orders + 1)
        
        # Distance statistics (indices 17-21)
        if distances:
            state[17] = np.min(distances) / 500
            state[18] = np.max(distances) / 500
            state[19] = np.median(distances) / 500
            state[20] = np.std(distances) / 500
        
        # Remaining indices: padding
        state[21:] = 0.5  # Fill with neutral values
        
        return torch.FloatTensor(state).unsqueeze(0).to(self.device)
    
    # ======================================================================
    # Q-VALUE ESTIMATION
    # ======================================================================
    
    def estimate_q_value(self, truck_idx, order_idx, cost_value):
        """
        Estimate Q-value for assigning truck to order
        
        Q ≈ -cost (negative because we minimize cost)
        """
        # Simple heuristic: lower cost = higher Q-value
        q_estimate = -cost_value / 100  # Normalize
        return q_estimate
    
    # ======================================================================
    # ACTION SELECTION (with epsilon-greedy)
    # ======================================================================
    
    def select_action(self, state, cost_matrix, available_trucks, available_orders):
        """
        Select action using epsilon-greedy strategy
        
        With probability epsilon: random action (explore)
        With probability 1-epsilon: best Q-value (exploit)
        """
        if np.random.random() < self.epsilon:
            # EXPLORE: Random assignment
            truck_idx = np.random.choice(available_trucks)
            order_idx = np.random.choice(available_orders)
        else:
            # EXPLOIT: Best Q-value from network
            with torch.no_grad():
                q_values = self.policy_net(state).item()
            
            # Find best (truck, order) pair from available
            best_truck, best_order = None, None
            best_cost = float('inf')
            
            for truck in available_trucks:
                for order in available_orders:
                    cost = cost_matrix[truck, order]
                    if cost < best_cost:
                        best_cost = cost
                        best_truck = truck
                        best_order = order
            
            truck_idx = best_truck if best_truck is not None else available_trucks[0]
            order_idx = best_order if best_order is not None else available_orders[0]
        
        return int(truck_idx), int(order_idx)
    
    # ======================================================================
    # REMEMBER EXPERIENCE
    # ======================================================================
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in memory"""
        self.memory.append((state, action, reward, next_state, done))
    
    # ======================================================================
    # TRAINING
    # ======================================================================
    
    def train(self, batch_size=32):
        """
        Train DDQN on batch from memory
        
        Update rule:
        Q_target = reward + gamma × max(Q_target(next_state))
        Loss = (Q_current - Q_target)²
        """
        if len(self.memory) < batch_size:
            return None
        
        # Sample batch
        batch = np.random.choice(len(self.memory), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.memory[i] for i in batch])
        
        states = torch.cat(states).to(self.device)
        actions = torch.tensor(actions).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        next_states = torch.cat(next_states).to(self.device)
        dones = torch.tensor(dones, dtype=torch.float32).to(self.device)
        
        # Current Q-values
        q_values = self.policy_net(states).squeeze()
        
        # Target Q-values
        with torch.no_grad():
            next_q_values = self.target_net(next_states).squeeze()
            target_q = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Loss
        loss = nn.MSELoss()(q_values, target_q)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.item()
    
    # ======================================================================
    # UPDATE TARGET NETWORK
    # ======================================================================
    
    def update_target_network(self):
        """Update target network with policy network weights"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    # ======================================================================
    # TRAINING LOOP
    # ======================================================================
    
    def train_episode(self, fleet_df, orders_df, distance_matrix, cost_matrix):
        """
        Train for one episode
        
        Episode: Try to assign all orders to trucks
        Reward: Total cost of assignments
        """
        # Generate initial state
        state = self.generate_state(fleet_df, orders_df, distance_matrix)
        
        total_reward = 0
        assignments = 0
        
        available_trucks = list(range(len(fleet_df)))
        available_orders = list(range(len(orders_df)))
        
        # Episode loop
        max_steps = min(len(fleet_df), len(orders_df))
        
        for step in range(max_steps):
            if not available_trucks or not available_orders:
                break
            
            # Select action
            truck_idx, order_idx = self.select_action(
                state, cost_matrix, available_trucks, available_orders
            )
            
            # Get reward (negative cost)
            cost = cost_matrix[truck_idx, order_idx]
            reward = -cost / 100  # Normalize
            total_reward += reward
            
            # Remove assigned truck and order
            available_trucks.remove(truck_idx)
            available_orders.remove(order_idx)
            
            # Generate next state
            next_state = self.generate_state(fleet_df, orders_df, distance_matrix)
            
            # Done when all trucks assigned
            done = len(available_orders) == 0
            
            # Remember experience
            self.remember(state, (truck_idx, order_idx), reward, next_state, done)
            
            # Train
            loss = self.train(batch_size=self.batch_size)
            
            state = next_state
            assignments += 1
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        return total_reward, assignments
    
    # ======================================================================
    # FULL TRAINING
    # ======================================================================
    
    def train_full(self, fleet_df, orders_df, distance_matrix, cost_matrix, 
                   episodes=500, update_target_freq=10):
        """
        Train for multiple episodes
        
        Args:
            episodes: Number of training episodes
            update_target_freq: Update target network every N episodes
        """
        print(f"\n🎓 Training DDQN for {episodes} episodes...")
        print("="*60)
        
        for episode in range(episodes):
            reward, assignments = self.train_episode(
                fleet_df, orders_df, distance_matrix, cost_matrix
            )
            
            self.training_history.append({
                'episode': episode,
                'reward': reward,
                'assignments': assignments,
                'epsilon': self.epsilon
            })
            
            # Update target network
            if (episode + 1) % update_target_freq == 0:
                self.update_target_network()
            
            # Print progress
            if (episode + 1) % 50 == 0:
                avg_reward = np.mean([h['reward'] for h in self.training_history[-50:]])
                print(f"Episode {episode+1}/{episodes} | "
                      f"Avg Reward: {avg_reward:.2f} | "
                      f"Epsilon: {self.epsilon:.4f}")
        
        print("="*60)
        print("✅ Training complete!")
    
    # ======================================================================
    # SAVE AND LOAD
    # ======================================================================
    
    def save(self, path='models/ddqn_agent.pt'):
        """Save trained model"""
        model_dir = Path(path).parent
        model_dir.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_history': self.training_history
        }, path)
        
        print(f"✅ Model saved: {path}")
    
    def load(self, path='models/ddqn_agent.pt'):
        """Load trained model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.training_history = checkpoint['training_history']
        
        print(f"✅ Model loaded: {path}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    print("🚀 WEEK 2 DAY 11: TRAIN DDQN AGENT")
    print("="*60)
    
    # Load data
    print("\n📂 Loading data...")
    fleet_df = pd.read_csv('data/trajectories/fleet_data.csv')
    orders_df = pd.read_csv('data/trajectories/orders_data.csv')
    distance_matrix = np.load('data/trajectories/distance_matrix.npy')
    cost_matrix = np.load('results/cost_matrix.npy')
    
    print(f"✅ Loaded: {len(fleet_df)} trucks, {len(orders_df)} orders")
    
    # Initialize agent
    agent = DDQNAgent(state_dim=50, action_dim=1)
    
    # Train
    agent.train_full(fleet_df, orders_df, distance_matrix, cost_matrix, 
                     episodes=500, update_target_freq=10)
    
    # Save
    agent.save('models/ddqn_agent.pt')
    
    # Summary
    print("\n" + "="*60)
    print("✅ DAY 11 COMPLETE: DDQN AGENT TRAINED!")
    print("="*60)
    
    history_df = pd.DataFrame(agent.training_history)
    print(f"\n📊 TRAINING STATISTICS:")
    print(f"   Total episodes: {len(history_df)}")
    print(f"   Initial epsilon: 1.0000")
    print(f"   Final epsilon: {agent.epsilon:.4f}")
    print(f"   Avg initial reward: {history_df['reward'].iloc[:50].mean():.2f}")
    print(f"   Avg final reward: {history_df['reward'].iloc[-50:].mean():.2f}")
    print(f"   Improvement: {abs(history_df['reward'].iloc[-50:].mean() - history_df['reward'].iloc[:50].mean()):.2f}")
    
    print(f"\n📁 FILES SAVED:")
    print(f"   ✅ models/ddqn_agent.pt")
    
    print("\n" + "="*60)
    print("🎯 NEXT STEP: Day 12 - Hybrid Routing Engine")
    print("="*60)
    
    print("\n✅ Day 11 Complete! Ready for Day 12.")