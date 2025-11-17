"""
Advanced Routing Engine
Implements A*, Dijkstra, and multi-objective routing optimization
"""

import networkx as nx
import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass
import heapq
from enum import Enum


class RoutePreference(Enum):
    """Route optimization preferences"""
    FASTEST = "fastest"
    SHORTEST = "shortest"
    SCENIC = "scenic"
    TOLL_FREE = "toll_free"
    FUEL_EFFICIENT = "fuel_efficient"
    LEAST_CONGESTED = "least_congested"


@dataclass
class RouteResult:
    """Result of route computation"""
    path: List[int]  # List of intersection IDs
    total_distance: float  # meters
    estimated_time: float  # seconds
    total_toll_cost: float  # currency
    scenic_score: float  # 0-10
    fuel_estimate: float  # liters
    congestion_level: float  # 0-1
    alternative_routes: List['RouteResult'] = None


class RouteOptimizer:
    """Advanced routing engine with multiple algorithms and preferences"""

    def __init__(self, road_network):
        """
        Args:
            road_network: RoadNetwork instance
        """
        self.network = road_network
        self.graph = road_network.graph

    def find_route(
        self,
        source: int,
        target: int,
        preference: RoutePreference = RoutePreference.FASTEST,
        avoid_tolls: bool = False,
        avoid_highways: bool = False,
        max_alternatives: int = 3
    ) -> RouteResult:
        """
        Find optimal route based on preferences

        Args:
            source: Start intersection ID
            target: Destination intersection ID
            preference: Routing preference
            avoid_tolls: Whether to avoid toll roads
            avoid_highways: Whether to avoid highways
            max_alternatives: Number of alternative routes to compute

        Returns:
            RouteResult with optimal path and alternatives
        """
        # Select weight function based on preference
        weight_func = self._get_weight_function(preference, avoid_tolls, avoid_highways)

        # Compute primary route using A*
        try:
            path = self._astar(source, target, weight_func)
        except nx.NetworkXNoPath:
            # Try Dijkstra as fallback
            try:
                path = self._dijkstra(source, target, weight_func)
            except nx.NetworkXNoPath:
                return None

        # Calculate route metrics
        route_metrics = self._calculate_route_metrics(path)

        # Find alternative routes
        alternatives = self._find_alternative_routes(
            source, target, path, preference, max_alternatives
        )

        return RouteResult(
            path=path,
            total_distance=route_metrics['distance'],
            estimated_time=route_metrics['time'],
            total_toll_cost=route_metrics['toll_cost'],
            scenic_score=route_metrics['scenic_score'],
            fuel_estimate=route_metrics['fuel'],
            congestion_level=route_metrics['congestion'],
            alternative_routes=alternatives
        )

    def _astar(
        self,
        source: int,
        target: int,
        weight_func: Callable
    ) -> List[int]:
        """
        A* pathfinding algorithm

        Args:
            source: Start node
            target: End node
            weight_func: Function to calculate edge weight

        Returns:
            List of nodes in path
        """
        # Heuristic: Euclidean distance
        def heuristic(n1, n2):
            pos1 = self.network.intersections[n1]
            pos2 = self.network.intersections[n2]
            return np.sqrt((pos2.x - pos1.x)**2 + (pos2.y - pos1.y)**2)

        # Priority queue: (f_score, node)
        open_set = [(0, source)]
        came_from = {}

        # Cost from start to node
        g_score = {source: 0}

        # Estimated total cost
        f_score = {source: heuristic(source, target)}

        while open_set:
            current_f, current = heapq.heappop(open_set)

            if current == target:
                # Reconstruct path
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                return list(reversed(path))

            for neighbor in self.network.get_neighbors(current):
                # Calculate tentative g_score
                edge_data = self.graph[current][neighbor][0]
                edge_weight = weight_func(current, neighbor, edge_data)

                if edge_weight == float('inf'):
                    continue  # Skip closed roads

                tentative_g = g_score[current] + edge_weight

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + heuristic(neighbor, target)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

        raise nx.NetworkXNoPath(f"No path from {source} to {target}")

    def _dijkstra(
        self,
        source: int,
        target: int,
        weight_func: Callable
    ) -> List[int]:
        """
        Dijkstra's algorithm

        Args:
            source: Start node
            target: End node
            weight_func: Function to calculate edge weight

        Returns:
            List of nodes in path
        """
        # Priority queue: (distance, node)
        queue = [(0, source)]
        distances = {source: 0}
        previous = {}

        while queue:
            current_dist, current = heapq.heappop(queue)

            if current == target:
                # Reconstruct path
                path = [current]
                while current in previous:
                    current = previous[current]
                    path.append(current)
                return list(reversed(path))

            if current_dist > distances.get(current, float('inf')):
                continue

            for neighbor in self.network.get_neighbors(current):
                edge_data = self.graph[current][neighbor][0]
                weight = weight_func(current, neighbor, edge_data)

                if weight == float('inf'):
                    continue

                distance = current_dist + weight

                if distance < distances.get(neighbor, float('inf')):
                    distances[neighbor] = distance
                    previous[neighbor] = current
                    heapq.heappush(queue, (distance, neighbor))

        raise nx.NetworkXNoPath(f"No path from {source} to {target}")

    def _get_weight_function(
        self,
        preference: RoutePreference,
        avoid_tolls: bool,
        avoid_highways: bool
    ) -> Callable:
        """Get weight function based on routing preference"""

        def weight_fastest(src, tgt, edge_data):
            road = edge_data['road']
            if road.is_closed:
                return float('inf')
            if avoid_tolls and road.toll_cost > 0:
                return float('inf')
            if avoid_highways and road.road_type.value == 'highway':
                return float('inf')
            return road.get_travel_time()

        def weight_shortest(src, tgt, edge_data):
            road = edge_data['road']
            if road.is_closed:
                return float('inf')
            if avoid_tolls and road.toll_cost > 0:
                return float('inf')
            if avoid_highways and road.road_type.value == 'highway':
                return float('inf')
            return road.length

        def weight_scenic(src, tgt, edge_data):
            road = edge_data['road']
            if road.is_closed:
                return float('inf')
            # Lower weight for more scenic roads
            return road.get_travel_time() / max(road.scenic_score, 0.1)

        def weight_toll_free(src, tgt, edge_data):
            road = edge_data['road']
            if road.is_closed or road.toll_cost > 0:
                return float('inf')
            return road.get_travel_time()

        def weight_fuel_efficient(src, tgt, edge_data):
            road = edge_data['road']
            if road.is_closed:
                return float('inf')
            # Favor constant speed roads (less acceleration/deceleration)
            # Penalize steep gradients
            gradient_penalty = 1 + abs(road.gradient) * 0.1
            return road.get_travel_time() * gradient_penalty

        def weight_least_congested(src, tgt, edge_data):
            road = edge_data['road']
            if road.is_closed:
                return float('inf')
            # Weight by congestion level
            congestion_factor = 1 + road.current_traffic_density / 50.0
            return road.get_travel_time() * congestion_factor

        weight_map = {
            RoutePreference.FASTEST: weight_fastest,
            RoutePreference.SHORTEST: weight_shortest,
            RoutePreference.SCENIC: weight_scenic,
            RoutePreference.TOLL_FREE: weight_toll_free,
            RoutePreference.FUEL_EFFICIENT: weight_fuel_efficient,
            RoutePreference.LEAST_CONGESTED: weight_least_congested,
        }

        return weight_map.get(preference, weight_fastest)

    def _calculate_route_metrics(self, path: List[int]) -> Dict:
        """Calculate comprehensive metrics for a route"""
        total_distance = 0.0
        total_time = 0.0
        total_toll = 0.0
        scenic_scores = []
        fuel_estimate = 0.0
        congestion_levels = []

        for i in range(len(path) - 1):
            road = self.network.get_road(path[i], path[i + 1])
            if road:
                total_distance += road.length
                total_time += road.get_travel_time()
                total_toll += road.toll_cost
                scenic_scores.append(road.scenic_score)
                congestion_levels.append(road.current_traffic_density)

                # Simplified fuel calculation
                avg_speed = road.speed_limit / 3.6  # m/s
                fuel_estimate += (road.length / 1000.0) * 0.08  # ~8L/100km

        return {
            'distance': total_distance,
            'time': total_time,
            'toll_cost': total_toll,
            'scenic_score': np.mean(scenic_scores) if scenic_scores else 0.0,
            'fuel': fuel_estimate,
            'congestion': np.mean(congestion_levels) if congestion_levels else 0.0
        }

    def _find_alternative_routes(
        self,
        source: int,
        target: int,
        primary_path: List[int],
        preference: RoutePreference,
        max_alternatives: int
    ) -> List[RouteResult]:
        """
        Find alternative routes using penalty method

        Temporarily increase weights of edges in primary path to find alternatives
        """
        alternatives = []

        for attempt in range(max_alternatives):
            # Penalize edges in previous paths
            penalty_edges = set()
            penalty_edges.update(zip(primary_path[:-1], primary_path[1:]))

            for alt_route in alternatives:
                penalty_edges.update(zip(alt_route.path[:-1], alt_route.path[1:]))

            # Create modified weight function
            base_weight_func = self._get_weight_function(preference, False, False)

            def penalized_weight(src, tgt, edge_data):
                base = base_weight_func(src, tgt, edge_data)
                if (src, tgt) in penalty_edges:
                    return base * 1.5  # 50% penalty
                return base

            try:
                alt_path = self._astar(source, target, penalized_weight)

                # Check if sufficiently different from existing routes
                if self._is_sufficiently_different(alt_path, primary_path):
                    metrics = self._calculate_route_metrics(alt_path)
                    alternatives.append(RouteResult(
                        path=alt_path,
                        total_distance=metrics['distance'],
                        estimated_time=metrics['time'],
                        total_toll_cost=metrics['toll_cost'],
                        scenic_score=metrics['scenic_score'],
                        fuel_estimate=metrics['fuel'],
                        congestion_level=metrics['congestion']
                    ))
            except nx.NetworkXNoPath:
                break

        return alternatives

    def _is_sufficiently_different(
        self,
        path1: List[int],
        path2: List[int],
        threshold: float = 0.3
    ) -> bool:
        """Check if two paths are sufficiently different"""
        # Calculate Jaccard distance
        set1 = set(path1)
        set2 = set(path2)

        if not set1 or not set2:
            return False

        intersection = len(set1 & set2)
        union = len(set1 | set2)

        jaccard_similarity = intersection / union
        return jaccard_similarity < (1 - threshold)

    def update_route_with_traffic(
        self,
        current_position: int,
        original_route: List[int],
        destination: int
    ) -> Tuple[List[int], bool]:
        """
        Dynamically update route based on current traffic conditions

        Args:
            current_position: Current intersection
            original_route: Original planned route
            destination: Final destination

        Returns:
            Tuple of (new_route, route_changed)
        """
        # Calculate cost of continuing on original route
        try:
            original_idx = original_route.index(current_position)
            remaining_original = original_route[original_idx:]
            original_metrics = self._calculate_route_metrics(remaining_original)
            original_time = original_metrics['time']
        except (ValueError, KeyError):
            original_time = float('inf')

        # Find new optimal route from current position
        new_route_result = self.find_route(
            current_position,
            destination,
            RoutePreference.FASTEST
        )

        if not new_route_result:
            return original_route[original_idx:], False

        # Compare times (with hysteresis to avoid frequent changes)
        if new_route_result.estimated_time < original_time * 0.9:  # 10% improvement needed
            return new_route_result.path, True
        else:
            return remaining_original, False
