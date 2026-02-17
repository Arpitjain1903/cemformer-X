import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import random
from collections import deque
from scipy.optimize import linear_sum_assignment
import heapq

# --- 1. SENSOR-DRIVEN STATE DETECTOR (CNN-BiGRU) ---
class TruckStateCNNBiGRU(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=64):
        super().__init__()
        self.cnn = nn.Conv1d(input_dim, 32, kernel_size=3, padding=1)
        self.bigru = nn.GRU(32, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, 3) # 0:Idle, 1:Moving, 2:Overloaded

    def forward(self, x):
        # x: [batch, channels, seq_len]
        x = torch.relu(self.cnn(x))
        x = x.transpose(1, 2)
        _, h_n = self.bigru(x)
        out = torch.cat((h_n[0], h_n[1]), dim=-1)
        return self.fc(out)

# --- 2. THE INTEGRATED LOGISTICS ENGINE ---
class LogisticsEngine:
    def __init__(self, num_trucks=10):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # RL-HM: DDQN Parameters
        self.state_size = 8 # Expanded for Kiln Feed & Exergy awareness
        self.policy_net = self._build_net(self.state_size, 1).to(self.device)
        self.memory = deque(maxlen=5000)
        
        # State Detector
        self.state_detector = TruckStateCNNBiGRU().to(self.device)
        
        # Fleet Initialization
        self.truck_data = pd.DataFrame({
            'truck_id': range(num_trucks),
            'status': ['idle'] * num_trucks,
            'fuel_efficiency': np.random.uniform(0.7, 0.9, num_trucks)
        })

    def _build_net(self, in_dim, out_dim):
        return nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, out_dim)
        )

    def get_dynamic_matching(self, orders, kiln_feed_rate, kiln_exergy_eff):
        """
        RL-HM: DDQN-enhanced Hungarian Matching with Kiln Context.
        """
        available_trucks = self.truck_data[self.truck_data['status'] == 'idle']
        if available_trucks.empty or orders.empty: return []

        cost_matrix = np.zeros((len(available_trucks), len(orders)))
        
        for i, (t_idx, truck) in enumerate(available_trucks.iterrows()):
            for j, (o_idx, order) in enumerate(orders.iterrows()):
                # CONTEXTUAL STATE VECTOR
                # [Order_Qty, Distance, Kiln_Feed, Kiln_Exergy, Truck_Eff, ... ]
                state_vec = np.array([
                    order['quantity'], order['distance'], 
                    kiln_feed_rate, kiln_exergy_eff, 
                    truck['fuel_efficiency'], 0.5, 0.5, 0.5
                ])
                state_tensor = torch.FloatTensor(state_vec).to(self.device)
                
                with torch.no_grad():
                    # Predict Matching Reward (Q-Value)
                    q_val = self.policy_net(state_tensor).item()
                
                # Maximize Q-value using Hungarian Minimization
                cost_matrix[i, j] = -q_val 

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        results = []
        for r, c in zip(row_ind, col_ind):
            results.append({
                'truck_id': available_trucks.iloc[r]['truck_id'],
                'order_id': orders.iloc[c]['order_id'],
                'matching_score': -cost_matrix[r, c]
            })
        return results

    def hybrid_routing(self, start_node, goal_node, road_network):
        """
        Algorithm 3: Dijkstra + RL-A* refinement.
        Minimizes distance (Dijkstra) + Energy/Exergy Destruction (RL).
        """
        # Multi-objective weights from research
        alpha, gamma = 0.6, 0.4 # alpha=Distance weight, gamma=RL/Exergy weight
        
        # Priority Queue: (f_score, current_node)
        open_set = [(0, start_node)]
        came_from = {}
        g_score = {node: float('inf') for node in road_network.nodes()}
        g_score[start_node] = 0

        while open_set:
            # Select node with lowest f_score (Estimated total cost)
            _, current = heapq.heappop(open_set)

            if current == goal_node:
                return self._reconstruct_path(came_from, current)

            for neighbor in road_network.neighbors(current):
                # 1. Calculate Physical Cost (Distance/Energy)
                edge_data = road_network[current][neighbor]
                dist_cost = edge_data.get('weight', 1.0)
                tentative_g = g_score[current] + dist_cost

                if tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    
                    # 2. RL-Refinement: Get Q-value for this "state"
                    # State = [Node_ID, Traffic_Level, Load_Factor, 0.5]
                    state_vec = self.get_node_state(neighbor, order_quantity=100)
                    state_tensor = torch.FloatTensor(state_vec).to(self.device)
                    
                    with torch.no_grad():
                        # The RL network predicts the "Matching/Routing Reward"
                        # We use -q_val because we want to MINIMIZE cost
                        rl_h_cost = -self.policy_net(state_tensor).item()
                    
                    # 3. Final Multi-Objective f_score
                    # f(n) = alpha * g(n) + gamma * RL_Heuristic(n)
                    f_score = (alpha * tentative_g) + (gamma * rl_h_cost)
                    
                    heapq.heappush(open_set, (f_score, neighbor))
        return None