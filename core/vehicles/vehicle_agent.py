"""
Vehicle Agent Implementation
Supports multiple vehicle types with different behaviors and priorities
"""

import numpy as np
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import uuid


class VehicleType(Enum):
    """Types of vehicles in the simulation"""
    CAR = "car"
    BUS = "bus"
    TRUCK = "truck"
    AMBULANCE = "ambulance"
    FIRE_TRUCK = "fire_truck"
    POLICE = "police"
    TAXI = "taxi"
    DELIVERY = "delivery"
    MOTORCYCLE = "motorcycle"


class VehicleState(Enum):
    """Current state of vehicle"""
    IDLE = "idle"
    MOVING = "moving"
    WAITING = "waiting"
    TURNING = "turning"
    PARKING = "parking"
    EMERGENCY = "emergency"
    ARRIVED = "arrived"


@dataclass
class VehicleProperties:
    """Physical and behavioral properties of vehicle types"""
    vehicle_type: VehicleType
    max_speed: float  # m/s
    max_acceleration: float  # m/s²
    max_deceleration: float  # m/s²
    length: float  # meters
    width: float  # meters
    priority: int  # 0-10, higher = more priority
    can_use_bus_lane: bool = False
    can_break_traffic_rules: bool = False  # Emergency vehicles
    fuel_efficiency: float = 1.0  # L/100km
    passenger_capacity: int = 1
    cargo_capacity: float = 0.0  # kg


# Predefined vehicle properties
VEHICLE_PROPERTIES = {
    VehicleType.CAR: VehicleProperties(
        vehicle_type=VehicleType.CAR,
        max_speed=50.0,  # 180 km/h
        max_acceleration=2.5,
        max_deceleration=4.5,
        length=4.5,
        width=2.0,
        priority=3,
        fuel_efficiency=7.5,
        passenger_capacity=5
    ),
    VehicleType.BUS: VehicleProperties(
        vehicle_type=VehicleType.BUS,
        max_speed=25.0,  # 90 km/h
        max_acceleration=1.2,
        max_deceleration=3.5,
        length=12.0,
        width=2.5,
        priority=5,
        can_use_bus_lane=True,
        fuel_efficiency=25.0,
        passenger_capacity=50
    ),
    VehicleType.TRUCK: VehicleProperties(
        vehicle_type=VehicleType.TRUCK,
        max_speed=22.0,  # 80 km/h
        max_acceleration=1.0,
        max_deceleration=3.0,
        length=15.0,
        width=2.5,
        priority=2,
        fuel_efficiency=30.0,
        cargo_capacity=20000.0
    ),
    VehicleType.AMBULANCE: VehicleProperties(
        vehicle_type=VehicleType.AMBULANCE,
        max_speed=55.0,  # 200 km/h
        max_acceleration=3.0,
        max_deceleration=5.0,
        length=6.0,
        width=2.3,
        priority=10,
        can_break_traffic_rules=True,
        fuel_efficiency=12.0,
        passenger_capacity=4
    ),
    VehicleType.FIRE_TRUCK: VehicleProperties(
        vehicle_type=VehicleType.FIRE_TRUCK,
        max_speed=35.0,  # 125 km/h
        max_acceleration=2.0,
        max_deceleration=4.0,
        length=10.0,
        width=2.5,
        priority=10,
        can_break_traffic_rules=True,
        fuel_efficiency=35.0,
        passenger_capacity=6
    ),
    VehicleType.POLICE: VehicleProperties(
        vehicle_type=VehicleType.POLICE,
        max_speed=60.0,  # 215 km/h
        max_acceleration=3.5,
        max_deceleration=5.5,
        length=5.0,
        width=2.0,
        priority=9,
        can_break_traffic_rules=True,
        fuel_efficiency=10.0,
        passenger_capacity=4
    ),
    VehicleType.TAXI: VehicleProperties(
        vehicle_type=VehicleType.TAXI,
        max_speed=45.0,  # 160 km/h
        max_acceleration=2.3,
        max_deceleration=4.3,
        length=4.5,
        width=2.0,
        priority=4,
        fuel_efficiency=8.0,
        passenger_capacity=4
    ),
    VehicleType.DELIVERY: VehicleProperties(
        vehicle_type=VehicleType.DELIVERY,
        max_speed=30.0,  # 108 km/h
        max_acceleration=1.8,
        max_deceleration=4.0,
        length=5.5,
        width=2.2,
        priority=3,
        fuel_efficiency=12.0,
        cargo_capacity=1500.0
    ),
    VehicleType.MOTORCYCLE: VehicleProperties(
        vehicle_type=VehicleType.MOTORCYCLE,
        max_speed=55.0,  # 200 km/h
        max_acceleration=4.0,
        max_deceleration=6.0,
        length=2.2,
        width=0.8,
        priority=3,
        fuel_efficiency=3.5,
        passenger_capacity=2
    ),
}


class VehicleAgent:
    """Autonomous vehicle agent with routing and decision-making"""

    def __init__(
        self,
        vehicle_type: VehicleType,
        start_position: Tuple[float, float],
        start_intersection: int,
        destination_intersection: int,
        route: Optional[List[int]] = None
    ):
        self.id = str(uuid.uuid4())
        self.vehicle_type = vehicle_type
        self.properties = VEHICLE_PROPERTIES[vehicle_type]

        # Position and movement
        self.position = start_position
        self.speed = 0.0  # m/s
        self.acceleration = 0.0  # m/s²
        self.heading = 0.0  # radians

        # Route information
        self.current_intersection = start_intersection
        self.destination_intersection = destination_intersection
        self.route: List[int] = route or []
        self.route_index = 0
        self.current_road_segment = None

        # State
        self.state = VehicleState.IDLE
        self.waiting_time = 0.0  # seconds
        self.total_travel_time = 0.0  # seconds
        self.total_distance = 0.0  # meters

        # Current road segment info
        self.distance_on_segment = 0.0  # meters traveled on current segment
        self.current_lane = 0

        # Trip statistics
        self.fuel_consumed = 0.0  # liters
        self.stops_count = 0
        self.route_deviations = 0

        # Preferences
        self.route_preference = "fastest"  # fastest, shortest, scenic, toll_free
        self.aggressiveness = 0.5  # 0-1, affects following distance and lane changes

    def update(self, dt: float, road_network, weather: str = "clear") -> None:
        """
        Update vehicle state for one time step

        Args:
            dt: Time step in seconds
            road_network: RoadNetwork instance
            weather: Current weather condition
        """
        self.total_travel_time += dt

        if self.state == VehicleState.ARRIVED:
            return

        # Check if arrived
        if self.current_intersection == self.destination_intersection:
            self.state = VehicleState.ARRIVED
            self.speed = 0.0
            return

        # Get current and next intersection
        if self.route_index >= len(self.route):
            self.state = VehicleState.ARRIVED
            return

        next_intersection = self.route[self.route_index]

        # Get road segment
        road = road_network.get_road(self.current_intersection, next_intersection)
        if not road:
            print(f"Warning: No road from {self.current_intersection} to {next_intersection}")
            self.state = VehicleState.ARRIVED
            return

        if road.is_closed:
            # Need rerouting
            self.state = VehicleState.WAITING
            self.waiting_time += dt
            return

        # Calculate desired speed
        desired_speed = min(
            self.properties.max_speed,
            road.speed_limit / 3.6  # Convert km/h to m/s
        )

        # Simplified: assume no lead vehicle for now
        # In full simulation, would check for vehicles ahead
        lead_vehicle_speed = desired_speed
        distance_to_lead = float('inf')

        # Calculate acceleration using IDM
        from core.physics.vehicle_physics import VehiclePhysicsEngine
        physics = VehiclePhysicsEngine()

        accel = physics.calculate_acceleration(
            self.speed,
            desired_speed,
            lead_vehicle_speed,
            distance_to_lead,
            weather
        )

        # Update speed
        self.speed = max(0, self.speed + accel * dt)
        self.acceleration = accel

        # Update position
        distance_traveled = self.speed * dt
        self.total_distance += distance_traveled
        self.distance_on_segment += distance_traveled

        # Update fuel consumption
        self.fuel_consumed += physics.calculate_fuel_consumption(
            self.speed, accel, distance_traveled
        )

        # Check if reached next intersection
        if self.distance_on_segment >= road.length:
            # Reached intersection
            self.current_intersection = next_intersection
            self.route_index += 1
            self.distance_on_segment = 0.0

            # Check traffic light if present
            intersection = road_network.intersections[next_intersection]
            if intersection.has_traffic_light:
                # Simplified: random chance of stopping
                if np.random.random() < 0.3:  # 30% chance of red light
                    self.state = VehicleState.WAITING
                    self.waiting_time += 10.0  # Average wait time
                    self.stops_count += 1
                    self.speed = 0.0

            # Update position to intersection
            self.position = (intersection.x, intersection.y)

        else:
            # Still on road segment - interpolate position
            progress = self.distance_on_segment / road.length
            src_inter = road_network.intersections[self.current_intersection]
            tgt_inter = road_network.intersections[next_intersection]

            self.position = (
                src_inter.x + (tgt_inter.x - src_inter.x) * progress,
                src_inter.y + (tgt_inter.y - src_inter.y) * progress
            )

            self.state = VehicleState.MOVING

    def get_stats(self) -> Dict:
        """Get vehicle statistics"""
        avg_speed = self.total_distance / max(self.total_travel_time, 0.1)

        return {
            'id': self.id,
            'type': self.vehicle_type.value,
            'state': self.state.value,
            'total_distance_km': self.total_distance / 1000.0,
            'total_time_min': self.total_travel_time / 60.0,
            'avg_speed_kmh': avg_speed * 3.6,
            'current_speed_kmh': self.speed * 3.6,
            'fuel_consumed_l': self.fuel_consumed,
            'stops_count': self.stops_count,
            'waiting_time_min': self.waiting_time / 60.0,
            'route_completion': (self.route_index / max(len(self.route), 1)) * 100
        }

    def set_route(self, route: List[int]) -> None:
        """Set new route for vehicle"""
        self.route = route
        self.route_index = 0
        self.distance_on_segment = 0.0
        self.route_deviations += 1

    def get_eta(self, road_network) -> float:
        """
        Estimate time to arrival (seconds)

        Simple estimate based on remaining distance and average speed
        """
        if not self.route or self.route_index >= len(self.route):
            return 0.0

        remaining_distance = 0.0

        # Current segment remaining
        if self.route_index < len(self.route):
            current_target = self.route[self.route_index]
            road = road_network.get_road(self.current_intersection, current_target)
            if road:
                remaining_distance += road.length - self.distance_on_segment

        # Remaining segments
        for i in range(self.route_index, len(self.route) - 1):
            road = road_network.get_road(self.route[i], self.route[i + 1])
            if road:
                remaining_distance += road.length

        # Estimate time (assuming average speed of 40 km/h)
        avg_speed = 40.0 / 3.6  # m/s
        return remaining_distance / avg_speed

    def __repr__(self):
        return (f"VehicleAgent(id={self.id[:8]}, type={self.vehicle_type.value}, "
                f"state={self.state.value}, speed={self.speed:.1f}m/s)")
