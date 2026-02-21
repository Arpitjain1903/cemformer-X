# ============================================================================
# routing_engine.py - Week 2 Day 12
# ============================================================================
# Hybrid routing: Dijkstra + A* + RL refinement

import numpy as np
import heapq
from pathlib import Path
import json
import torch
import torch.nn as nn
import pandas as pd

class DijkstraRouter:
    """Stage 1: Dijkstra's shortest path algorithm"""
    
    def __init__(self, distance_matrix):
        """
        Initialize Dijkstra router
        
        Args:
            distance_matrix: [num_locations, num_locations] symmetric matrix
        """
        self.distance_matrix = distance_matrix
        self.num_locations = len(distance_matrix)
    
    def find_shortest_path(self, start, goal):
        """
        Find shortest path from start to goal
        
        Returns:
            (path, total_distance)
        """
        # Initialize distances and parent tracking
        distances = np.full(self.num_locations, np.inf)
        distances[start] = 0
        parent = [-1] * self.num_locations
        
        # Priority queue: (distance, node)
        pq = [(0, start)]
        visited = set()
        
        while pq:
            current_dist, current = heapq.heappop(pq)
            
            if current in visited:
                continue
            
            visited.add(current)
            
            # Found goal
            if current == goal:
                break
            
            # Check neighbors
            for neighbor in range(self.num_locations):
                if neighbor not in visited:
                    edge_cost = self.distance_matrix[current, neighbor]
                    new_dist = distances[current] + edge_cost
                    
                    if new_dist < distances[neighbor]:
                        distances[neighbor] = new_dist
                        parent[neighbor] = current
                        heapq.heappush(pq, (new_dist, neighbor))
        
        # Reconstruct path
        path = []
        node = goal
        while node != -1:
            path.append(node)
            node = parent[node]
        
        path.reverse()
        total_distance = distances[goal]
        
        return path, total_distance


class AStarRouter:
    """Stage 2: A* search with constraints"""
    
    def __init__(self, distance_matrix, location_coords):
        """
        Initialize A* router
        
        Args:
            distance_matrix: Distance matrix
            location_coords: [num_locations, 2] with (lat, lon)
        """
        self.distance_matrix = distance_matrix
        self.location_coords = location_coords
        self.num_locations = len(distance_matrix)
    
    def heuristic(self, node, goal):
        """
        Heuristic function: Euclidean distance
        
        This guides A* toward the goal
        """
        dx = self.location_coords[node, 0] - self.location_coords[goal, 0]
        dy = self.location_coords[node, 1] - self.location_coords[goal, 1]
        return np.sqrt(dx*dx + dy*dy)
    
    def find_path_with_constraints(self, start, goal, constraints=None):
        """
        Find path using A* with constraints
        
        Constraints:
        {
            'max_distance': 500,
            'max_time': 10,
            'max_fuel': 100
        }
        """
        if constraints is None:
            constraints = {}
        
        max_distance = constraints.get('max_distance', 1000)
        
        # Initialize
        g_score = {i: np.inf for i in range(self.num_locations)}
        g_score[start] = 0
        
        f_score = {i: np.inf for i in range(self.num_locations)}
        f_score[start] = self.heuristic(start, goal)
        
        parent = {}
        open_set = [(f_score[start], start)]
        closed_set = set()
        
        while open_set:
            _, current = heapq.heappop(open_set)
            
            if current in closed_set:
                continue
            
            closed_set.add(current)
            
            # Found goal
            if current == goal:
                break
            
            # Expand neighbors
            for neighbor in range(self.num_locations):
                if neighbor in closed_set:
                    continue
                
                edge_cost = self.distance_matrix[current, neighbor]
                
                # Constraint check
                if g_score[current] + edge_cost > max_distance:
                    continue
                
                tentative_g = g_score[current] + edge_cost
                
                if tentative_g < g_score[neighbor]:
                    parent[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.heuristic(neighbor, goal)
                    
                    if neighbor not in [item[1] for item in open_set]:
                        heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        # Reconstruct path
        path = []
        node = goal
        while node in parent:
            path.append(node)
            node = parent[node]
        path.append(start)
        path.reverse()
        
        total_distance = g_score[goal]
        
        return path, total_distance


class RLRouteRefiner:
    """Stage 3: RL-based route refinement"""
    
    def __init__(self, distance_matrix, hidden_dim=32):
        """
        Initialize RL refiner
        
        Learns to prefer efficient routes
        """
        self.distance_matrix = distance_matrix
        self.num_locations = len(distance_matrix)
        
        # Simple network to evaluate route quality
        self.value_net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1)  # Output: route quality score
        )
    
    def extract_features(self, path, distance_matrix):
        """
        Extract features from a path
        
        Features:
        - Total distance
        - Number of hops
        - Average hop distance
        - Variance in hop distances
        """
        if len(path) < 2:
            return np.array([0, 0, 0, 0])
        
        distances = []
        for i in range(len(path)-1):
            d = distance_matrix[path[i], path[i+1]]
            distances.append(d)
        
        total_dist = sum(distances)
        num_hops = len(path) - 1
        avg_dist = total_dist / (num_hops + 1)
        var_dist = np.var(distances) if len(distances) > 1 else 0
        
        features = np.array([
            total_dist / 500,           # Normalize
            num_hops / 50,
            avg_dist / 500,
            var_dist / 50000
        ])
        
        return features
    
    def evaluate_route(self, path):
        """
        Evaluate route quality using learned network
        
        Returns: Quality score (higher = better)
        """
        features = self.extract_features(path, self.distance_matrix)
        features_tensor = torch.FloatTensor(features).unsqueeze(0)
        
        with torch.no_grad():
            quality = self.value_net(features_tensor).item()
        
        return quality
    
    def try_2opt_swap(self, path):
        """2-opt using actual distances, not RL"""
        
        improved = True
        
        while improved:
            improved = False
            
            for i in range(1, len(path)-2):
                for j in range(i+1, len(path)):
                    # Original distance
                    orig_dist = (
                        self.distance_matrix[path[i-1], path[i]] +
                        self.distance_matrix[path[j-1], path[j]]
                    )
                    
                    # Swapped distance
                    swap_dist = (
                        self.distance_matrix[path[i-1], path[j-1]] +
                        self.distance_matrix[path[i], path[j]]
                    )
                    
                    # Keep swap if it's better
                    if swap_dist < orig_dist:
                        path = path[:i] + path[i:j][::-1] + path[j:]
                        improved = True
                        break
                
                if improved:
                    break
        
        return path



class HybridRouter:
    """Complete hybrid routing system"""
    
    def __init__(self, distance_matrix, location_coords, distance_matrix_save_path=None):
        """Initialize all three stages"""
        self.dijkstra = DijkstraRouter(distance_matrix)
        self.astar = AStarRouter(distance_matrix, location_coords)
        self.rl_refiner = RLRouteRefiner(distance_matrix)
        self.distance_matrix = distance_matrix
        self.location_coords = location_coords
        
        self.routing_stats = []
    
    def route_order(self, start, goal, constraints=None):
        """
        3-stage hybrid routing
        
        Stage 1: Dijkstra baseline
        Stage 2: A* refinement
        Stage 3: RL improvement
        
        Returns: Best path, statistics
        """
        # STAGE 1: Dijkstra (guaranteed optimal)
        dijkstra_path, dijkstra_dist = self.dijkstra.find_shortest_path(start, goal)
        
        # STAGE 2: A* (constraint-aware)
        astar_path, astar_dist = self.astar.find_path_with_constraints(
            start, goal, constraints
        )
        
        # STAGE 3: RL refinement on best so far
        best_path = astar_path if astar_dist < dijkstra_dist else dijkstra_path
        best_dist = min(astar_dist, dijkstra_dist)
        
        refined_path = self.rl_refiner.try_2opt_swap(best_path)
        refined_dist = self._calculate_path_distance(refined_path)
        
        # Statistics
        stats = {
            'start': start,
            'goal': goal,
            'dijkstra_distance': float(dijkstra_dist),
            'astar_distance': float(astar_dist),
            'refined_distance': float(refined_dist),
            'improvement_pct': float((best_dist - refined_dist) / best_dist * 100) if best_dist > 0 else 0,
            'final_path_length': len(refined_path)
        }
        
        self.routing_stats.append(stats)
        
        return refined_path, refined_dist, stats
    
    def _calculate_path_distance(self, path):
        """Calculate total distance for a path"""
        total = 0
        for i in range(len(path)-1):
            total += self.distance_matrix[path[i], path[i+1]]
        return total
    
    def get_statistics(self):
        """Get routing statistics"""
        if not self.routing_stats:
            return {}
        
        df = pd.DataFrame(self.routing_stats)
        
        return {
            'total_routes': len(df),
            'avg_dijkstra_dist': float(df['dijkstra_distance'].mean()),
            'avg_astar_dist': float(df['astar_distance'].mean()),
            'avg_refined_dist': float(df['refined_distance'].mean()),
            'avg_improvement_pct': float(df['improvement_pct'].mean()),
            'total_improvement_pct': float(
                (df['dijkstra_distance'].sum() - df['refined_distance'].sum()) / 
                df['dijkstra_distance'].sum() * 100
            )
        }


# ============================================================================
# TESTING & MAIN EXECUTION
# ============================================================================

if __name__ == '__main__':
    print("🚀 WEEK 2 DAY 12: HYBRID ROUTING ENGINE")
    print("="*60)
    
    # Load data
    print("\n📂 Loading data...")
    distance_matrix = np.load('data/trajectories/distance_matrix.npy')
    locations_df = pd.read_csv('data/trajectories/locations.csv')
    location_coords = locations_df[['latitude', 'longitude']].values
    
    print(f"✅ Loaded: {len(location_coords)} locations")
    
    # Initialize router
    print("\n🗺️ Initializing hybrid routing system...")
    router = HybridRouter(distance_matrix, location_coords)
    print("✅ Dijkstra, A*, and RL stages initialized!")
    
    # Test routing on multiple orders
    print("\n🛣️ Testing routing on random orders...")
    print("="*60)
    
    num_test_routes = 20
    
    for i in range(num_test_routes):
        start = np.random.randint(0, len(location_coords))
        goal = np.random.randint(0, len(location_coords))
        
        if start == goal:
            continue
        
        path, distance, stats = router.route_order(start, goal)
        
        if (i + 1) % 5 == 0:
            print(f"Route {i+1}/{num_test_routes}:")
            print(f"  Dijkstra: {stats['dijkstra_distance']:.1f} km")
            print(f"  A*:       {stats['astar_distance']:.1f} km")
            print(f"  Refined:  {stats['refined_distance']:.1f} km")
            print(f"  Improvement: {stats['improvement_pct']:.1f}%")
    
    # Statistics
    print("\n" + "="*60)
    print("✅ ROUTING COMPLETE!")
    print("="*60)
    
    stats = router.get_statistics()
    
    print(f"\n📊 HYBRID ROUTING STATISTICS:")
    print(f"   Total routes optimized: {stats['total_routes']}")
    print(f"   Avg Dijkstra distance: {stats['avg_dijkstra_dist']:.1f} km")
    print(f"   Avg A* distance:       {stats['avg_astar_dist']:.1f} km")
    print(f"   Avg refined distance:  {stats['avg_refined_dist']:.1f} km")
    print(f"   Avg improvement:       {stats['avg_improvement_pct']:.1f}%")
    print(f"   Total improvement:     {stats['total_improvement_pct']:.1f}%")
    
    # Save statistics
    print(f"\n💾 Saving results...")
    
    stats_path = Path('results/routing_statistics.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"✅ Saved: {stats_path}")
    
    # Save detailed logs
    log_path = Path('results/routing_logs.json')
    with open(log_path, 'w') as f:
        json.dump(router.routing_stats, f, indent=2)
    
    print(f"✅ Saved: {log_path}")
    
    print("\n" + "="*60)
    print("✅ DAY 12 COMPLETE: HYBRID ROUTING ENGINE!")
    print("="*60)
    print("🎯 NEXT STEP: Day 13 - Logistics Dashboard")
    print("="*60)
    
    print("\n✅ Day 12 Complete! Ready for Day 13.")