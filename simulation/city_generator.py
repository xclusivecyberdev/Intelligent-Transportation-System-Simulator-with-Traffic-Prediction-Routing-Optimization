"""
City Map Generator
Creates fictional city layouts with realistic road networks
"""

import numpy as np
from typing import Tuple, List, Optional
from core.graph.road_network import RoadNetwork, RoadType
import json


class CityGenerator:
    """Generates fictional city road networks"""

    def __init__(self, seed: Optional[int] = None):
        """
        Args:
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
        self.network = None

    def generate_grid_city(
        self,
        width: int = 10,
        height: int = 10,
        block_size: float = 200.0,
        irregularity: float = 0.1
    ) -> RoadNetwork:
        """
        Generate a grid-based city layout

        Args:
            width: Number of blocks in x direction
            height: Number of blocks in y direction
            block_size: Size of each block in meters
            irregularity: Amount of randomness (0-1)

        Returns:
            RoadNetwork instance
        """
        network = RoadNetwork()

        # Create grid of intersections
        intersection_map = {}

        for i in range(width + 1):
            for j in range(height + 1):
                # Add some irregularity to positions
                x = i * block_size + np.random.uniform(-block_size * irregularity,
                                                       block_size * irregularity)
                y = j * block_size + np.random.uniform(-block_size * irregularity,
                                                       block_size * irregularity)

                # Determine if intersection should have traffic light
                # More likely at major intersections
                has_light = (i % 3 == 0 and j % 3 == 0) or np.random.random() < 0.3

                # Add parking randomly
                parking_spots = np.random.randint(0, 50) if np.random.random() < 0.4 else 0

                intersection_id = network.add_intersection(
                    x=x,
                    y=y,
                    has_traffic_light=has_light,
                    parking_spots=parking_spots
                )

                intersection_map[(i, j)] = intersection_id

        # Create roads between intersections
        for i in range(width + 1):
            for j in range(height + 1):
                current_id = intersection_map[(i, j)]

                # Horizontal roads
                if i < width:
                    next_id = intersection_map[(i + 1, j)]

                    # Determine road type
                    if j % 5 == 0:
                        road_type = RoadType.ARTERIAL
                        speed_limit = 60.0
                        lanes = 4
                    elif j % 3 == 0:
                        road_type = RoadType.COLLECTOR
                        speed_limit = 50.0
                        lanes = 2
                    else:
                        road_type = RoadType.LOCAL
                        speed_limit = 40.0
                        lanes = 2

                    # Random features
                    has_bus_lane = (road_type == RoadType.ARTERIAL and
                                   np.random.random() < 0.5)
                    scenic_score = np.random.uniform(1, 8)

                    network.add_road(
                        current_id, next_id,
                        road_type=road_type,
                        speed_limit=speed_limit,
                        lanes=lanes,
                        has_bus_lane=has_bus_lane,
                        scenic_score=scenic_score
                    )

                # Vertical roads
                if j < height:
                    next_id = intersection_map[(i, j + 1)]

                    # Determine road type
                    if i % 5 == 0:
                        road_type = RoadType.ARTERIAL
                        speed_limit = 60.0
                        lanes = 4
                    elif i % 3 == 0:
                        road_type = RoadType.COLLECTOR
                        speed_limit = 50.0
                        lanes = 2
                    else:
                        road_type = RoadType.LOCAL
                        speed_limit = 40.0
                        lanes = 2

                    has_bus_lane = (road_type == RoadType.ARTERIAL and
                                   np.random.random() < 0.5)
                    scenic_score = np.random.uniform(1, 8)

                    network.add_road(
                        current_id, next_id,
                        road_type=road_type,
                        speed_limit=speed_limit,
                        lanes=lanes,
                        has_bus_lane=has_bus_lane,
                        scenic_score=scenic_score
                    )

        self.network = network
        return network

    def generate_radial_city(
        self,
        num_rings: int = 5,
        num_spokes: int = 8,
        ring_spacing: float = 500.0
    ) -> RoadNetwork:
        """
        Generate a radial/hub city layout (like Paris)

        Args:
            num_rings: Number of concentric rings
            num_spokes: Number of radial spokes
            ring_spacing: Distance between rings in meters

        Returns:
            RoadNetwork instance
        """
        network = RoadNetwork()

        # Center intersection
        center_id = network.add_intersection(
            x=0, y=0,
            has_traffic_light=True,
            is_roundabout=True
        )

        intersection_map = {(0, 0): center_id}

        # Create rings and spokes
        for ring in range(1, num_rings + 1):
            radius = ring * ring_spacing
            points_in_ring = num_spokes * ring  # More points in outer rings

            for point in range(points_in_ring):
                angle = 2 * np.pi * point / points_in_ring
                x = radius * np.cos(angle)
                y = radius * np.sin(angle)

                has_light = (ring == num_rings or point % 4 == 0)

                intersection_id = network.add_intersection(
                    x=x, y=y,
                    has_traffic_light=has_light,
                    parking_spots=np.random.randint(0, 40)
                )

                intersection_map[(ring, point)] = intersection_id

        # Create radial roads (spokes)
        for spoke in range(num_spokes):
            prev_id = center_id

            for ring in range(1, num_rings + 1):
                points_in_ring = num_spokes * ring
                point_idx = spoke * ring

                if point_idx < points_in_ring:
                    current_id = intersection_map[(ring, point_idx)]

                    # Spokes are major roads
                    network.add_road(
                        prev_id, current_id,
                        road_type=RoadType.ARTERIAL,
                        speed_limit=70.0,
                        lanes=4,
                        has_bus_lane=True
                    )

                    prev_id = current_id

        # Create ring roads
        for ring in range(1, num_rings + 1):
            points_in_ring = num_spokes * ring

            for point in range(points_in_ring):
                current_id = intersection_map[(ring, point)]
                next_point = (point + 1) % points_in_ring
                next_id = intersection_map[(ring, next_point)]

                # Ring roads - highways for outer rings
                if ring >= num_rings - 1:
                    road_type = RoadType.HIGHWAY
                    speed_limit = 90.0
                    lanes = 6
                else:
                    road_type = RoadType.COLLECTOR
                    speed_limit = 50.0
                    lanes = 3

                network.add_road(
                    current_id, next_id,
                    road_type=road_type,
                    speed_limit=speed_limit,
                    lanes=lanes
                )

        self.network = network
        return network

    def generate_organic_city(
        self,
        num_intersections: int = 100,
        area_size: float = 5000.0,
        connectivity: float = 0.3
    ) -> RoadNetwork:
        """
        Generate an organic/natural city layout

        Args:
            num_intersections: Number of intersections to create
            area_size: Size of city area (meters)
            connectivity: Road connection probability (0-1)

        Returns:
            RoadNetwork instance
        """
        network = RoadNetwork()

        # Generate random intersection positions
        intersection_ids = []

        for _ in range(num_intersections):
            x = np.random.uniform(0, area_size)
            y = np.random.uniform(0, area_size)

            has_light = np.random.random() < 0.25
            parking = np.random.randint(0, 60) if np.random.random() < 0.3 else 0

            intersection_id = network.add_intersection(
                x=x, y=y,
                has_traffic_light=has_light,
                parking_spots=parking
            )

            intersection_ids.append(intersection_id)

        # Connect intersections based on proximity and connectivity parameter
        positions = [(network.intersections[i].x, network.intersections[i].y)
                    for i in intersection_ids]

        for i, id1 in enumerate(intersection_ids):
            # Find nearby intersections
            distances = []
            for j, id2 in enumerate(intersection_ids):
                if i != j:
                    dist = np.sqrt((positions[i][0] - positions[j][0])**2 +
                                 (positions[i][1] - positions[j][1])**2)
                    distances.append((dist, j, id2))

            # Sort by distance and connect to nearest neighbors
            distances.sort()

            num_connections = int(np.random.poisson(connectivity * 10))
            num_connections = min(num_connections, len(distances), 6)

            for k in range(num_connections):
                dist, j, id2 = distances[k]

                # Don't connect if too far
                if dist > area_size * 0.3:
                    continue

                # Determine road type based on distance
                if dist < 200:
                    road_type = RoadType.LOCAL
                    speed_limit = 30.0
                    lanes = 1
                elif dist < 500:
                    road_type = RoadType.COLLECTOR
                    speed_limit = 50.0
                    lanes = 2
                else:
                    road_type = RoadType.ARTERIAL
                    speed_limit = 60.0
                    lanes = 3

                # Check if road already exists
                if not network.get_road(id1, id2) and not network.get_road(id2, id1):
                    network.add_road(
                        id1, id2,
                        road_type=road_type,
                        speed_limit=speed_limit,
                        lanes=lanes,
                        scenic_score=np.random.uniform(2, 9)
                    )

        self.network = network
        return network

    def add_highway_system(self, network: RoadNetwork, num_highways: int = 2):
        """
        Add highway system to existing network

        Args:
            network: Existing RoadNetwork
            num_highways: Number of highways to add
        """
        intersections = list(network.intersections.keys())

        for _ in range(num_highways):
            # Pick random start and end
            start_id = np.random.choice(intersections)
            end_id = np.random.choice(intersections)

            if start_id == end_id:
                continue

            # Create highway with toll
            network.add_road(
                start_id, end_id,
                road_type=RoadType.HIGHWAY,
                speed_limit=120.0,
                lanes=6,
                toll_cost=np.random.uniform(5, 15),
                scenic_score=np.random.uniform(1, 5)
            )

    def save_to_file(self, filename: str):
        """Save generated city to JSON file"""
        if not self.network:
            raise ValueError("No network generated yet")

        data = {
            'intersections': [],
            'roads': []
        }

        # Save intersections
        for inter_id, inter in self.network.intersections.items():
            data['intersections'].append({
                'id': inter_id,
                'x': inter.x,
                'y': inter.y,
                'has_traffic_light': inter.has_traffic_light,
                'parking_spots': inter.parking_spots
            })

        # Save roads
        for (src, tgt), roads in self.network.road_segments.items():
            for road in roads:
                data['roads'].append({
                    'source': src,
                    'target': tgt,
                    'length': road.length,
                    'lanes': road.lanes,
                    'speed_limit': road.speed_limit,
                    'road_type': road.road_type.value,
                    'has_bus_lane': road.has_bus_lane,
                    'toll_cost': road.toll_cost,
                    'scenic_score': road.scenic_score
                })

        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load_from_file(filename: str) -> RoadNetwork:
        """Load city from JSON file"""
        with open(filename, 'r') as f:
            data = json.load(f)

        network = RoadNetwork()

        # Load intersections
        id_map = {}
        for inter_data in data['intersections']:
            new_id = network.add_intersection(
                x=inter_data['x'],
                y=inter_data['y'],
                has_traffic_light=inter_data.get('has_traffic_light', False),
                parking_spots=inter_data.get('parking_spots', 0)
            )
            id_map[inter_data['id']] = new_id

        # Load roads
        for road_data in data['roads']:
            src = id_map[road_data['source']]
            tgt = id_map[road_data['target']]

            network.add_road(
                src, tgt,
                length=road_data.get('length'),
                lanes=road_data.get('lanes', 2),
                speed_limit=road_data.get('speed_limit', 50.0),
                road_type=RoadType(road_data.get('road_type', 'local')),
                has_bus_lane=road_data.get('has_bus_lane', False),
                toll_cost=road_data.get('toll_cost', 0.0),
                scenic_score=road_data.get('scenic_score', 5.0)
            )

        return network
