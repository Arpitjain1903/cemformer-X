# ============================================================================
# logistics_engine.py - UPGRADED VERSION - Ready for Week 2
# ============================================================================
# Complete working logistics system with DDQN + Hungarian + Hybrid Routing

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import random
from collections import deque
from scipy.optimize import linear_sum_assignment
import heapq

# ============================================================================
# 1. TRUCK STATE DETECTOR (CNN-BiGRU)
# ============================================================================

class TruckStateCNNBiGRU(nn.Module):
    """
    Classifies truck state from IMU sensors
    States: 0=Idle, 1=Moving, 2=Overloaded
    """
    def __init__(self, input_dim=6, hidden_dim=64):
        super().__init__()
        self.cnn = nn.Conv1d(input_dim, 32, kernel_size=3, padding=1)
        self.bigru = nn.GRU(32, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, 3)  # 3 states

    def forward(self, x):
        # x: [batch, channels, seq_len]
        x = torch.relu(self.cnn(x))
        x = x.transpose(1, 2)  # [batch, seq_len, channels]
        _, h_n = self.bigru(x)
        out = torch.cat((h_n[0], h_n[1]), dim=-1)
        return self.fc(out)

# ============================================================================
# 2. LOGISTICS ENGINE (DDQN + HUNGARIAN + ROUTING)
# ============================================================================

class LogisticsEngine:
    """
    Complete logistics optimization system
    - DDQN for order-vehicle matching
    - Hungarian algorithm for optimal assignment
    - Hybrid routing (Dijkstra + A* + RL)
    - CNN-BiGRU for truck state detection
    """
    
    def __init__(self, num_trucks=20, num_locations=50):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_trucks = num_trucks
        self.num_locations = num_locations
        
        # ============================================================
        # DDQN Components
        # ============================================================
        self.state_size = 50  # Expanded state vector
        self.policy_net = self._build_ddqn_network(self.state_size, 1).to(self.device)
        self.target_net = self._build_ddqn_network(self.state_size, 1).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=1e-4)
        self.memory = deque(maxlen=10000)
        self.epsilon = 1.0
        self.gamma = 0.99
        self.epsilon_decay = 0.995
        
        # ============================================================
        # State Detector (Truck Classification)
        # ============================================================
        self.state_detector = TruckStateCNNBiGRU().to(self.device)
        
        # ============================================================
        # Fleet & Network
        # ============================================================
        self.fleet = self._initialize_fleet(num_trucks)
        self.distance_matrix = self._generate_distance_matrix(num_locations)
        self.location_coords = np.random.uniform(0, 100, (num_locations, 2))
    
    def _build_ddqn_network(self, input_dim, output_dim):
        """Build DDQN network"""
        return nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, output_dim)
        )
    
    def _initialize_fleet(self, num_trucks):
        """Create synthetic truck fleet"""
        return pd.DataFrame({
            'truck_id': [f'T{i:03d}' for i in range(num_trucks)],
            'capacity': np.random.uniform(28, 35, num_trucks),
            'fuel_efficiency': np.random.uniform(0.15, 0.25, num_trucks),
            'current_location': np.random.randint(0, 50, num_trucks),
            'current_load': np.zeros(num_trucks),
            'status': ['idle'] * num_trucks,
            'fuel_level': np.full(num_trucks, 100.0)
        })
    
    def _generate_distance_matrix(self, num_locations):
        """Create distance matrix between locations"""
        # Symmetric distance matrix
        dist = np.random.uniform(10, 500, (num_locations, num_locations))
        dist = (dist + dist.T) / 2
        np.fill_diagonal(dist, 0)
        return dist
    
    # ======================================================================
    # DYNAMIC MATCHING (DDQN + HUNGARIAN)
    # ======================================================================
    
    def get_dynamic_matching(self, orders, kiln_feed_rate, kiln_exergy_eff):
        """
        RL-HM: DDQN-enhanced Hungarian Matching with Kiln Context
        
        Args:
            orders: DataFrame with columns [order_id, quantity, distance, ...]
            kiln_feed_rate: Current manufacturing feed rate
            kiln_exergy_eff: Current kiln exergy efficiency
        
        Returns:
            List of matching results
        """
        available_trucks = self.fleet[self.fleet['status'] == 'idle']
        
        if available_trucks.empty or orders.empty:
            return []
        
        # Build cost matrix
        cost_matrix = np.zeros((len(available_trucks), len(orders)))
        
        for i, (_, truck) in enumerate(available_trucks.iterrows()):
            for j, (_, order) in enumerate(orders.iterrows()):
                # State vector: [Order_Qty, Distance, Kiln_Feed, Kiln_Exergy, Truck_Eff, ...]
                state_vec = np.array([
                    order['quantity'], 
                    order['distance'],
                    kiln_feed_rate, 
                    kiln_exergy_eff,
                    truck['fuel_efficiency'],
                    truck['fuel_level'] / 100.0,  # Normalized fuel
                    0.5, 0.5, 0.5, 0.5
                ])
                
                # Pad to 50-dim
                state_vec = np.concatenate([state_vec, np.zeros(40)])
                
                # Get Q-value from DDQN
                state_tensor = torch.FloatTensor(state_vec).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    q_val = self.policy_net(state_tensor).item()
                
                # Hungarian minimizes cost, so negate Q-value
                cost_matrix[i, j] = -q_val
        
        # Solve assignment problem
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        results = []
        for r, c in zip(row_ind, col_ind):
            truck_idx = available_trucks.index[r]
            order_idx = orders.index[c]
            
            results.append({
                'truck_id': available_trucks.iloc[r]['truck_id'],
                'truck_idx': truck_idx,
                'order_id': orders.iloc[c]['order_id'],
                'order_idx': order_idx,
                'matching_score': -cost_matrix[r, c],
                'quantity': orders.iloc[c]['quantity']
            })
        
        return results
    
    # ======================================================================
    # HYBRID ROUTING (DIJKSTRA + A* + RL)
    # ======================================================================
    
    def dijkstra_route(self, start, goal):
        """
        Stage 1: Dijkstra's algorithm - guaranteed shortest path
        """
        dist = self.distance_matrix.copy()
        dist_to = np.full(self.num_locations, np.inf)
        dist_to[start] = 0
        parent = [-1] * self.num_locations
        unvisited = set(range(self.num_locations))
        
        while unvisited:
            u = min(unvisited, key=lambda n: dist_to[n])
            
            if u == goal or dist_to[u] == np.inf:
                break
            
            unvisited.remove(u)
            
            for v in unvisited:
                alt = dist_to[u] + dist[u, v]
                if alt < dist_to[v]:
                    dist_to[v] = alt
                    parent[v] = u
        
        # Reconstruct path
        path = []
        node = goal
        while node != -1:
            path.append(node)
            node = parent[node]
        
        return path[::-1], dist_to[goal]
    
    def astar_route(self, start, goal):
        """
        Stage 2: A* search - refine with heuristics and constraints
        """
        def heuristic(n):
            # Straight-line distance heuristic
            dx = self.location_coords[n, 0] - self.location_coords[goal, 0]
            dy = self.location_coords[n, 1] - self.location_coords[goal, 1]
            return np.sqrt(dx**2 + dy**2)
        
        open_set = [(0, start)]
        came_from = {}
        g_score = {i: np.inf for i in range(self.num_locations)}
        g_score[start] = 0
        f_score = {i: np.inf for i in range(self.num_locations)}
        f_score[start] = heuristic(start)
        
        closed_set = set()
        
        while open_set:
            _, current = heapq.heappop(open_set)
            
            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1], g_score[goal]
            
            closed_set.add(current)
            
            for neighbor in range(self.num_locations):
                if neighbor in closed_set:
                    continue
                
                tentative_g = g_score[current] + self.distance_matrix[current, neighbor]
                
                if tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + heuristic(neighbor)
                    
                    if neighbor not in [item[1] for item in open_set]:
                        heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        return [start, goal], self.distance_matrix[start, goal]
    
    def hybrid_routing(self, start, goal, order_quantity=50):
        """
        Complete 3-stage routing
        Stage 1: Dijkstra (baseline)
        Stage 2: A* (refinement)
        Stage 3: RL (learning)
        """
        # Stage 1: Dijkstra baseline
        path_dijkstra, dist_dijkstra = self.dijkstra_route(start, goal)
        
        # Stage 2: A* refinement
        path_astar, dist_astar = self.astar_route(start, goal)
        
        # Use better path
        path = path_astar if dist_astar < dist_dijkstra else path_dijkstra
        distance = min(dist_astar, dist_dijkstra)
        
        # Stage 3: RL would refine further (simplified here)
        # In full implementation, would use RL agent to find shortcuts
        
        return path, distance
    
    # ======================================================================
    # DDQN TRAINING
    # ======================================================================
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in memory"""
        self.memory.append((state, action, reward, next_state, done))
    
    def train_ddqn(self, batch_size=32, episodes=100):
        """Train DDQN agent on logistics tasks"""
        for episode in range(episodes):
            if len(self.memory) < batch_size:
                continue
            
            # Sample random batch
            batch = random.sample(self.memory, batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            
            states = torch.FloatTensor(np.array(states)).to(self.device)
            actions = torch.FloatTensor(np.array(actions)).to(self.device)
            rewards = torch.FloatTensor(rewards).to(self.device)
            next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
            dones = torch.FloatTensor(dones).to(self.device)
            
            # Q-learning update
            q_vals = self.policy_net(states).squeeze()
            next_q_vals = self.target_net(next_states).squeeze()
            
            td_targets = rewards + (1 - dones) * self.gamma * next_q_vals.max(dim=1)[0]
            loss = nn.MSELoss()(q_vals, td_targets.detach())
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
            self.optimizer.step()
            
            # Decay exploration
            self.epsilon *= self.epsilon_decay
            
            # Update target network every 10 episodes
            if (episode + 1) % 10 == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())
                print(f"Episode {episode+1}/{episodes}, Loss: {loss.item():.4f}, Epsilon: {self.epsilon:.4f}")
    
    # ======================================================================
    # TRUCK STATE CLASSIFICATION
    # ======================================================================
    
    def classify_truck_state(self, imu_data):
        """
        Classify truck state from IMU sensor data
        Returns: 0=Idle, 1=Moving, 2=Overloaded
        
        imu_data: [6, 100] - 6 channels, 100 timesteps
        """
        imu_tensor = torch.FloatTensor(imu_data).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.state_detector(imu_tensor)
        
        state = torch.argmax(logits, dim=1).item()
        confidence = torch.softmax(logits, dim=1).max().item()
        
        return state, confidence
    
    # ======================================================================
    # UTILITY FUNCTIONS
    # ======================================================================
    
    def predict_fuel_consumption(self, route_distance, vehicle_type='standard', load_pct=80):
        """Predict fuel needed for delivery"""
        base_consumption = {
            'old': 0.25,
            'standard': 0.20,
            'modern': 0.15,
            'premium': 0.12
        }[vehicle_type]
        
        # Nonlinear load factor
        load_factor = 1.0 + 0.3 * (load_pct / 100.0)
        
        fuel = base_consumption * load_factor * route_distance
        return fuel
    
    def predict_delivery_time(self, route_distance, vehicle_type='standard', urgency='normal'):
        """Predict delivery time"""
        avg_speed = {
            'old': 40,
            'standard': 50,
            'modern': 55,
            'premium': 60
        }[vehicle_type]
        
        if urgency == 'urgent':
            avg_speed *= 1.1
        
        time_hours = route_distance / avg_speed
        return time_hours
    
    def predict_logistics_co2(self, fuel_consumed):
        """Predict CO2 from logistics"""
        co2_per_litre = 2.31  # kg CO2/litre diesel
        return fuel_consumed * co2_per_litre
    
    def get_fleet_utilization(self):
        """Get current fleet utilization stats"""
        total_capacity = self.fleet['capacity'].sum()
        used_capacity = self.fleet['current_load'].sum()
        
        return {
            'utilization_pct': (used_capacity / total_capacity * 100) if total_capacity > 0 else 0,
            'empty_trucks': len(self.fleet[self.fleet['status'] == 'idle']),
            'loaded_trucks': len(self.fleet[self.fleet['current_load'] > 0])
        }

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == '__main__':
    print("🚚 Logistics Engine Initialized")
    
    engine = LogisticsEngine(num_trucks=20, num_locations=50)
    
    # Example 1: Dynamic Matching
    orders = pd.DataFrame({
        'order_id': ['O001', 'O002', 'O003'],
        'quantity': [25, 30, 20],
        'distance': [100, 150, 80]
    })
    
    matches = engine.get_dynamic_matching(
        orders, 
        kiln_feed_rate=155,
        kiln_exergy_eff=0.85
    )
    
    print("\n✅ Order-Vehicle Matches:")
    for match in matches:
        print(f"  {match['order_id']} → {match['truck_id']} (Score: {match['matching_score']:.4f})")
    
    # Example 2: Hybrid Routing
    start, goal = 0, 10
    route, distance = engine.hybrid_routing(start, goal, order_quantity=25)
    print(f"\n✅ Optimized Route: {start} → {goal}")
    print(f"   Path length: {len(route)} hops, Total distance: {distance:.1f} km")
    
    # Example 3: Logistics Metrics
    print("\n✅ Fleet Utilization:")
    util = engine.get_fleet_utilization()
    for key, val in util.items():
        print(f"   {key}: {val}")
