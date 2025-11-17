"""
Main ITS Simulator
Orchestrates all components and runs the simulation
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import time

from core.graph.road_network import RoadNetwork
from core.vehicles.vehicle_agent import VehicleAgent, VehicleType
from routing.route_optimizer import RouteOptimizer, RoutePreference
from simulation.traffic_manager import TrafficManager
import random


class ITSSimulator:
    """Main Intelligent Transportation System Simulator"""

    def __init__(self, road_network: RoadNetwork, dt: float = 1.0):
        """
        Args:
            road_network: RoadNetwork instance
            dt: Simulation time step in seconds
        """
        self.network = road_network
        self.dt = dt
        self.current_time = 0.0  # Simulation time in seconds
        self.real_start_time = datetime.now()

        # Components
        self.traffic_manager = TrafficManager(road_network)
        self.route_optimizer = RouteOptimizer(road_network)

        # Vehicles
        self.vehicles: Dict[str, VehicleAgent] = {}
        self.completed_vehicles: List[VehicleAgent] = []

        # Statistics
        self.stats = {
            'total_vehicles_spawned': 0,
            'total_vehicles_completed': 0,
            'total_distance_traveled': 0.0,
            'total_fuel_consumed': 0.0,
            'average_speed': 0.0,
            'average_trip_time': 0.0
        }

        # Simulation state
        self.is_running = False
        self.step_count = 0

    def spawn_vehicle(
        self,
        vehicle_type: VehicleType,
        source: Optional[int] = None,
        destination: Optional[int] = None,
        route_preference: RoutePreference = RoutePreference.FASTEST
    ) -> Optional[str]:
        """
        Spawn a new vehicle in the simulation

        Args:
            vehicle_type: Type of vehicle
            source: Starting intersection (random if None)
            destination: Destination intersection (random if None)
            route_preference: Routing preference

        Returns:
            Vehicle ID or None if spawn failed
        """
        intersections = list(self.network.intersections.keys())

        if not intersections or len(intersections) < 2:
            return None

        # Random source and destination if not specified
        if source is None:
            source = random.choice(intersections)

        if destination is None:
            destination = random.choice([i for i in intersections if i != source])

        # Find route
        route_result = self.route_optimizer.find_route(
            source, destination, route_preference
        )

        if not route_result or not route_result.path:
            return None

        # Get starting position
        start_inter = self.network.intersections[source]
        start_pos = (start_inter.x, start_inter.y)

        # Create vehicle
        vehicle = VehicleAgent(
            vehicle_type=vehicle_type,
            start_position=start_pos,
            start_intersection=source,
            destination_intersection=destination,
            route=route_result.path
        )

        vehicle.route_preference = route_preference.value

        self.vehicles[vehicle.id] = vehicle
        self.stats['total_vehicles_spawned'] += 1

        return vehicle.id

    def spawn_random_vehicles(self, count: int, vehicle_types: Optional[List[VehicleType]] = None):
        """
        Spawn multiple random vehicles

        Args:
            count: Number of vehicles to spawn
            vehicle_types: List of vehicle types to randomly choose from
        """
        if vehicle_types is None:
            vehicle_types = [VehicleType.CAR, VehicleType.BUS, VehicleType.TRUCK,
                           VehicleType.TAXI]

        for _ in range(count):
            vtype = random.choice(vehicle_types)
            self.spawn_vehicle(vtype)

    def step(self):
        """Execute one simulation step"""
        # Update traffic manager
        self.traffic_manager.update(self.dt)

        # Update all vehicles
        completed = []

        for vehicle_id, vehicle in self.vehicles.items():
            # Update vehicle
            vehicle.update(
                self.dt,
                self.network,
                self.traffic_manager.weather.current_condition.value
            )

            # Check if completed
            if vehicle.state.value == 'arrived':
                completed.append(vehicle_id)
                self.completed_vehicles.append(vehicle)

                # Update statistics
                self.stats['total_vehicles_completed'] += 1
                self.stats['total_distance_traveled'] += vehicle.total_distance
                self.stats['total_fuel_consumed'] += vehicle.fuel_consumed

            # Dynamic rerouting check (every 60 seconds of travel)
            elif int(vehicle.total_travel_time) % 60 == 0 and vehicle.total_travel_time > 0:
                self._check_rerouting(vehicle)

        # Remove completed vehicles
        for vehicle_id in completed:
            del self.vehicles[vehicle_id]

        # Update road traffic density
        self._update_traffic_density()

        # Update statistics
        self._update_statistics()

        # Increment time
        self.current_time += self.dt
        self.step_count += 1

    def _check_rerouting(self, vehicle: VehicleAgent):
        """Check if vehicle should be rerouted due to traffic"""
        if vehicle.route_index >= len(vehicle.route):
            return

        # Get new route
        new_route, changed = self.route_optimizer.update_route_with_traffic(
            vehicle.current_intersection,
            vehicle.route,
            vehicle.destination_intersection
        )

        if changed:
            vehicle.set_route(new_route)

    def _update_traffic_density(self):
        """Update traffic density on all roads based on current vehicles"""
        # Reset densities
        for road in self.network.get_all_roads():
            road.current_vehicles.clear()

        # Count vehicles on each road
        for vehicle in self.vehicles.values():
            if vehicle.route_index < len(vehicle.route):
                next_intersection = vehicle.route[vehicle.route_index]
                road = self.network.get_road(vehicle.current_intersection, next_intersection)

                if road:
                    road.current_vehicles.append(vehicle.id)

                    # Update density (vehicles per km)
                    density = (len(road.current_vehicles) / (road.length / 1000.0)) / road.lanes
                    road.current_traffic_density = min(100, density)

    def _update_statistics(self):
        """Update simulation statistics"""
        if self.completed_vehicles:
            total_time = sum(v.total_travel_time for v in self.completed_vehicles)
            total_dist = sum(v.total_distance for v in self.completed_vehicles)

            self.stats['average_trip_time'] = total_time / len(self.completed_vehicles)
            self.stats['average_speed'] = (total_dist / total_time) * 3.6 if total_time > 0 else 0

    def run(self, duration: float, realtime: bool = False):
        """
        Run simulation for specified duration

        Args:
            duration: Simulation duration in seconds
            realtime: If True, run at realtime speed
        """
        self.is_running = True
        target_steps = int(duration / self.dt)

        print(f"Starting simulation for {duration}s ({target_steps} steps)")

        for step in range(target_steps):
            if not self.is_running:
                break

            step_start = time.time()

            self.step()

            # Print progress
            if step % 100 == 0:
                print(f"Step {step}/{target_steps} - Active vehicles: {len(self.vehicles)}")

            # Realtime simulation
            if realtime:
                elapsed = time.time() - step_start
                sleep_time = max(0, self.dt - elapsed)
                time.sleep(sleep_time)

        self.is_running = False
        print("Simulation completed")

    def stop(self):
        """Stop the simulation"""
        self.is_running = False

    def get_state(self) -> Dict:
        """Get current simulation state"""
        return {
            'current_time': self.current_time,
            'step_count': self.step_count,
            'active_vehicles': len(self.vehicles),
            'completed_vehicles': len(self.completed_vehicles),
            'network_stats': self.network.get_network_stats(),
            'traffic_stats': self.traffic_manager.get_statistics(),
            'simulation_stats': self.stats
        }

    def get_vehicle_positions(self) -> List[Dict]:
        """Get positions of all active vehicles"""
        positions = []

        for vehicle in self.vehicles.values():
            positions.append({
                'id': vehicle.id,
                'type': vehicle.vehicle_type.value,
                'position': vehicle.position,
                'speed': vehicle.speed * 3.6,  # Convert to km/h
                'state': vehicle.state.value,
                'route_progress': (vehicle.route_index / max(len(vehicle.route), 1)) * 100
            })

        return positions

    def get_traffic_heatmap(self) -> Dict[Tuple[int, int], float]:
        """
        Get traffic density heatmap

        Returns:
            Dictionary mapping (source, target) to density
        """
        heatmap = {}

        for (src, tgt), roads in self.network.road_segments.items():
            for road in roads:
                heatmap[(src, tgt)] = road.current_traffic_density

        return heatmap

    def export_trip_data(self) -> List[Dict]:
        """Export data from completed trips"""
        trips = []

        for vehicle in self.completed_vehicles:
            stats = vehicle.get_stats()
            trips.append(stats)

        return trips

    def reset(self):
        """Reset simulation to initial state"""
        self.vehicles.clear()
        self.completed_vehicles.clear()
        self.current_time = 0.0
        self.step_count = 0
        self.is_running = False

        # Reset statistics
        self.stats = {
            'total_vehicles_spawned': 0,
            'total_vehicles_completed': 0,
            'total_distance_traveled': 0.0,
            'total_fuel_consumed': 0.0,
            'average_speed': 0.0,
            'average_trip_time': 0.0
        }

        # Reset traffic manager
        self.traffic_manager = TrafficManager(self.network)

    def get_summary(self) -> Dict:
        """Get comprehensive simulation summary"""
        return {
            'simulation_time': self.current_time,
            'real_time_elapsed': (datetime.now() - self.real_start_time).total_seconds(),
            'total_steps': self.step_count,
            'vehicles': {
                'spawned': self.stats['total_vehicles_spawned'],
                'active': len(self.vehicles),
                'completed': self.stats['total_vehicles_completed']
            },
            'performance': {
                'total_distance_km': self.stats['total_distance_traveled'] / 1000.0,
                'total_fuel_l': self.stats['total_fuel_consumed'],
                'avg_speed_kmh': self.stats['average_speed'],
                'avg_trip_time_min': self.stats['average_trip_time'] / 60.0
            },
            'network': self.network.get_network_stats(),
            'traffic_management': self.traffic_manager.get_statistics()
        }
