"""
Road Network Graph Implementation
Represents city roads, intersections, and traffic infrastructure using graph theory.
"""

import networkx as nx
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
from enum import Enum


class RoadType(Enum):
    """Types of roads in the network"""
    HIGHWAY = "highway"
    ARTERIAL = "arterial"
    COLLECTOR = "collector"
    LOCAL = "local"
    RESIDENTIAL = "residential"


class TrafficLightState(Enum):
    """Traffic light states"""
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    ARROW_GREEN = "arrow_green"


@dataclass
class Intersection:
    """Represents an intersection/node in the road network"""
    id: int
    x: float
    y: float
    has_traffic_light: bool = False
    traffic_light_state: TrafficLightState = TrafficLightState.GREEN
    traffic_light_cycle_time: float = 60.0  # seconds
    is_roundabout: bool = False
    elevation: float = 0.0
    parking_spots: int = 0
    available_parking: int = 0

    def __post_init__(self):
        self.available_parking = self.parking_spots


@dataclass
class RoadSegment:
    """Represents a road segment/edge in the network"""
    source: int
    target: int
    length: float  # meters
    lanes: int = 2
    speed_limit: float = 50.0  # km/h
    road_type: RoadType = RoadType.LOCAL
    width: float = 3.5  # meters per lane
    current_traffic_density: float = 0.0  # vehicles per km
    max_capacity: int = 100  # vehicles
    current_vehicles: List[int] = field(default_factory=list)
    is_bidirectional: bool = True
    has_bus_lane: bool = False
    has_bike_lane: bool = False
    toll_cost: float = 0.0
    scenic_score: float = 0.0  # 0-10 scale
    is_closed: bool = False
    closure_reason: Optional[str] = None
    surface_quality: float = 1.0  # 0-1 scale
    gradient: float = 0.0  # slope percentage

    def get_travel_time(self, speed_factor: float = 1.0) -> float:
        """Calculate travel time based on current conditions"""
        if self.is_closed:
            return float('inf')

        # Adjust speed based on traffic density
        density_factor = 1.0 - (self.current_traffic_density / 100.0) * 0.5
        effective_speed = self.speed_limit * density_factor * speed_factor

        # Convert to seconds
        return (self.length / 1000.0) / (effective_speed / 3600.0)

    def can_accommodate_vehicle(self) -> bool:
        """Check if road can accommodate another vehicle"""
        return len(self.current_vehicles) < self.max_capacity and not self.is_closed


class RoadNetwork:
    """Graph-based road network representation"""

    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.intersections: Dict[int, Intersection] = {}
        self.road_segments: Dict[Tuple[int, int], List[RoadSegment]] = {}
        self.next_intersection_id = 0

    def add_intersection(self, x: float, y: float, **kwargs) -> int:
        """Add an intersection to the network"""
        intersection_id = self.next_intersection_id
        self.next_intersection_id += 1

        intersection = Intersection(id=intersection_id, x=x, y=y, **kwargs)
        self.intersections[intersection_id] = intersection

        self.graph.add_node(
            intersection_id,
            x=x,
            y=y,
            intersection=intersection
        )

        return intersection_id

    def add_road(self, source: int, target: int, **kwargs) -> RoadSegment:
        """Add a road segment between two intersections"""
        if source not in self.intersections or target not in self.intersections:
            raise ValueError("Source or target intersection not found")

        # Calculate distance if not provided
        if 'length' not in kwargs:
            src_inter = self.intersections[source]
            tgt_inter = self.intersections[target]
            kwargs['length'] = np.sqrt(
                (tgt_inter.x - src_inter.x)**2 +
                (tgt_inter.y - src_inter.y)**2
            )

        road = RoadSegment(source=source, target=target, **kwargs)

        # Store road segment
        key = (source, target)
        if key not in self.road_segments:
            self.road_segments[key] = []
        self.road_segments[key].append(road)

        # Add to graph
        self.graph.add_edge(
            source,
            target,
            length=road.length,
            travel_time=road.get_travel_time(),
            road=road
        )

        # Add reverse direction if bidirectional
        if road.is_bidirectional:
            reverse_road = RoadSegment(
                source=target,
                target=source,
                **{k: v for k, v in kwargs.items() if k != 'source' and k != 'target'}
            )

            reverse_key = (target, source)
            if reverse_key not in self.road_segments:
                self.road_segments[reverse_key] = []
            self.road_segments[reverse_key].append(reverse_road)

            self.graph.add_edge(
                target,
                source,
                length=reverse_road.length,
                travel_time=reverse_road.get_travel_time(),
                road=reverse_road
            )

        return road

    def get_road(self, source: int, target: int, index: int = 0) -> Optional[RoadSegment]:
        """Get a specific road segment"""
        key = (source, target)
        if key in self.road_segments and index < len(self.road_segments[key]):
            return self.road_segments[key][index]
        return None

    def update_traffic_density(self, source: int, target: int, density: float):
        """Update traffic density on a road segment"""
        road = self.get_road(source, target)
        if road:
            road.current_traffic_density = density
            # Update graph edge weight
            self.graph[source][target][0]['travel_time'] = road.get_travel_time()

    def close_road(self, source: int, target: int, reason: str = "maintenance"):
        """Close a road segment"""
        road = self.get_road(source, target)
        if road:
            road.is_closed = True
            road.closure_reason = reason
            self.graph[source][target][0]['travel_time'] = float('inf')

    def open_road(self, source: int, target: int):
        """Reopen a closed road segment"""
        road = self.get_road(source, target)
        if road:
            road.is_closed = False
            road.closure_reason = None
            self.graph[source][target][0]['travel_time'] = road.get_travel_time()

    def get_neighbors(self, intersection_id: int) -> List[int]:
        """Get neighboring intersections"""
        return list(self.graph.neighbors(intersection_id))

    def get_all_roads(self) -> List[RoadSegment]:
        """Get all road segments"""
        roads = []
        for road_list in self.road_segments.values():
            roads.extend(road_list)
        return roads

    def get_network_stats(self) -> Dict:
        """Get network statistics"""
        return {
            'num_intersections': len(self.intersections),
            'num_roads': len(self.get_all_roads()),
            'total_length_km': sum(r.length for r in self.get_all_roads()) / 1000.0,
            'avg_degree': np.mean([self.graph.degree(n) for n in self.graph.nodes()]),
            'is_connected': nx.is_weakly_connected(self.graph),
            'avg_clustering': nx.average_clustering(self.graph.to_undirected())
        }

    def get_position_dict(self) -> Dict[int, Tuple[float, float]]:
        """Get positions for visualization"""
        return {i: (inter.x, inter.y) for i, inter in self.intersections.items()}
