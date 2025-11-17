"""
Physics-based vehicle movement simulation
Models acceleration, braking, turning, and realistic vehicle behavior
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class VehiclePhysicsParams:
    """Physical parameters for vehicle simulation"""
    max_acceleration: float = 2.5  # m/s²
    max_deceleration: float = 4.5  # m/s²
    comfortable_acceleration: float = 1.5  # m/s²
    comfortable_deceleration: float = 3.0  # m/s²
    max_speed: float = 50.0  # m/s (180 km/h)
    length: float = 4.5  # meters
    width: float = 2.0  # meters
    reaction_time: float = 1.0  # seconds
    min_gap: float = 2.0  # minimum gap to lead vehicle (meters)
    time_headway: float = 1.5  # desired time gap (seconds)

    # Turning characteristics
    max_turning_speed: float = 8.0  # m/s (28.8 km/h)
    turning_deceleration_factor: float = 0.6

    # Weather impact factors
    wet_friction_factor: float = 0.8
    snow_friction_factor: float = 0.5
    ice_friction_factor: float = 0.3


class VehiclePhysicsEngine:
    """Simulates realistic vehicle physics"""

    def __init__(self, params: Optional[VehiclePhysicsParams] = None):
        self.params = params or VehiclePhysicsParams()

    def calculate_safe_speed(
        self,
        current_speed: float,
        lead_vehicle_speed: float,
        distance_to_lead: float
    ) -> float:
        """
        Calculate safe speed using Intelligent Driver Model (IDM)
        """
        if distance_to_lead == float('inf'):
            # No lead vehicle
            return self.params.max_speed

        # Desired minimum gap
        s_star = (
            self.params.min_gap +
            current_speed * self.params.time_headway +
            (current_speed * (current_speed - lead_vehicle_speed)) /
            (2 * np.sqrt(self.params.max_acceleration * self.params.comfortable_deceleration))
        )

        # Safe speed factor
        if distance_to_lead > 0:
            safe_factor = max(0, 1 - (s_star / distance_to_lead) ** 2)
            return current_speed * np.sqrt(safe_factor)
        else:
            return 0.0

    def calculate_acceleration(
        self,
        current_speed: float,
        desired_speed: float,
        lead_vehicle_speed: float,
        distance_to_lead: float,
        weather_condition: str = "clear"
    ) -> float:
        """
        Calculate acceleration using Intelligent Driver Model (IDM)

        Args:
            current_speed: Current vehicle speed (m/s)
            desired_speed: Target speed (m/s)
            lead_vehicle_speed: Speed of vehicle ahead (m/s)
            distance_to_lead: Distance to vehicle ahead (meters)
            weather_condition: Weather condition affecting friction

        Returns:
            Acceleration in m/s²
        """
        # Apply weather friction factor
        friction_factor = self._get_friction_factor(weather_condition)
        max_accel = self.params.max_acceleration * friction_factor
        max_decel = self.params.max_deceleration * friction_factor

        # Free road acceleration term
        delta = 4  # acceleration exponent
        accel_free = max_accel * (1 - (current_speed / desired_speed) ** delta)

        # Interaction term (braking due to lead vehicle)
        if distance_to_lead < float('inf'):
            s_star = (
                self.params.min_gap +
                max(0, current_speed * self.params.time_headway +
                    (current_speed * (current_speed - lead_vehicle_speed)) /
                    (2 * np.sqrt(max_accel * max_decel)))
            )

            if distance_to_lead > 0:
                accel_interaction = -max_accel * (s_star / distance_to_lead) ** 2
            else:
                accel_interaction = -max_decel
        else:
            accel_interaction = 0

        total_accel = accel_free + accel_interaction

        # Limit acceleration
        return np.clip(total_accel, -max_decel, max_accel)

    def calculate_braking_distance(
        self,
        current_speed: float,
        weather_condition: str = "clear"
    ) -> float:
        """
        Calculate minimum braking distance

        Args:
            current_speed: Current speed (m/s)
            weather_condition: Weather affecting braking

        Returns:
            Braking distance in meters
        """
        friction_factor = self._get_friction_factor(weather_condition)
        max_decel = self.params.max_deceleration * friction_factor

        # s = v²/(2a) + reaction_distance
        reaction_distance = current_speed * self.params.reaction_time
        braking_distance = (current_speed ** 2) / (2 * max_decel)

        return reaction_distance + braking_distance

    def calculate_turning_speed(
        self,
        curve_radius: float,
        weather_condition: str = "clear"
    ) -> float:
        """
        Calculate safe turning speed for a curve

        Args:
            curve_radius: Radius of the curve (meters)
            weather_condition: Weather affecting grip

        Returns:
            Safe turning speed in m/s
        """
        friction_factor = self._get_friction_factor(weather_condition)

        # v = sqrt(μ * g * r)
        # Simplified model
        g = 9.81  # gravity
        safe_speed = np.sqrt(friction_factor * g * curve_radius * 0.7)

        return min(safe_speed, self.params.max_turning_speed)

    def update_position(
        self,
        position: Tuple[float, float],
        velocity: float,
        heading: float,
        dt: float
    ) -> Tuple[float, float]:
        """
        Update vehicle position based on velocity and heading

        Args:
            position: Current (x, y) position
            velocity: Current speed (m/s)
            heading: Direction in radians
            dt: Time step (seconds)

        Returns:
            New (x, y) position
        """
        dx = velocity * np.cos(heading) * dt
        dy = velocity * np.sin(heading) * dt

        return (position[0] + dx, position[1] + dy)

    def calculate_lane_change_safety(
        self,
        current_speed: float,
        target_lane_lead_speed: float,
        target_lane_lead_distance: float,
        target_lane_rear_speed: float,
        target_lane_rear_distance: float
    ) -> bool:
        """
        Determine if lane change is safe

        Args:
            current_speed: Current vehicle speed
            target_lane_lead_speed: Speed of vehicle ahead in target lane
            target_lane_lead_distance: Distance to vehicle ahead in target lane
            target_lane_rear_speed: Speed of vehicle behind in target lane
            target_lane_rear_distance: Distance to vehicle behind in target lane

        Returns:
            True if lane change is safe
        """
        # Check gap to lead vehicle
        min_lead_gap = self.params.min_gap + current_speed * self.params.time_headway
        if target_lane_lead_distance < min_lead_gap:
            return False

        # Check gap to rear vehicle
        min_rear_gap = self.params.min_gap + target_lane_rear_speed * self.params.time_headway
        if target_lane_rear_distance < min_rear_gap:
            return False

        # Check relative speeds
        if target_lane_rear_speed - current_speed > 10:  # Rear vehicle approaching too fast
            return False

        return True

    def calculate_fuel_consumption(
        self,
        speed: float,
        acceleration: float,
        distance: float,
        vehicle_mass: float = 1500  # kg
    ) -> float:
        """
        Estimate fuel consumption (liters)

        Simplified model based on speed and acceleration
        """
        # Power required (simplified)
        drag_coefficient = 0.3
        frontal_area = 2.5  # m²
        air_density = 1.2  # kg/m³

        # Aerodynamic drag power
        drag_power = 0.5 * drag_coefficient * frontal_area * air_density * (speed ** 3)

        # Acceleration power
        accel_power = vehicle_mass * acceleration * speed

        # Total power (watts)
        total_power = max(0, drag_power + accel_power)

        # Convert to fuel consumption (very simplified)
        # Assuming ~25% engine efficiency
        efficiency = 0.25
        fuel_energy_density = 34.2e6  # J/L for gasoline

        time = distance / max(speed, 0.1)  # seconds
        energy_required = total_power * time  # Joules
        fuel_consumed = energy_required / (fuel_energy_density * efficiency)

        return max(0, fuel_consumed)

    def _get_friction_factor(self, weather_condition: str) -> float:
        """Get friction factor based on weather"""
        weather_map = {
            'clear': 1.0,
            'rain': self.params.wet_friction_factor,
            'light_rain': 0.9,
            'heavy_rain': 0.7,
            'snow': self.params.snow_friction_factor,
            'ice': self.params.ice_friction_factor,
            'fog': 0.95
        }
        return weather_map.get(weather_condition.lower(), 1.0)


class TrafficLightController:
    """Controls traffic light timing and state"""

    def __init__(self, cycle_time: float = 60.0, green_ratio: float = 0.5):
        """
        Args:
            cycle_time: Total cycle time in seconds
            green_ratio: Proportion of cycle that is green
        """
        self.cycle_time = cycle_time
        self.green_time = cycle_time * green_ratio
        self.yellow_time = 3.0  # seconds
        self.red_time = cycle_time - self.green_time - self.yellow_time
        self.current_time = 0.0

    def update(self, dt: float) -> str:
        """
        Update traffic light state

        Args:
            dt: Time step in seconds

        Returns:
            Current state: 'green', 'yellow', or 'red'
        """
        self.current_time = (self.current_time + dt) % self.cycle_time

        if self.current_time < self.green_time:
            return 'green'
        elif self.current_time < self.green_time + self.yellow_time:
            return 'yellow'
        else:
            return 'red'

    def time_until_green(self) -> float:
        """Calculate time until next green phase"""
        if self.current_time < self.green_time:
            return 0.0
        else:
            return self.cycle_time - self.current_time

    def adaptive_cycle(self, traffic_volume: float, max_cycle: float = 120.0,
                      min_cycle: float = 30.0) -> None:
        """
        Adjust cycle time based on traffic volume

        Args:
            traffic_volume: Current traffic volume (vehicles/hour)
            max_cycle: Maximum cycle time
            min_cycle: Minimum cycle time
        """
        # Increase cycle time with traffic volume
        normalized_volume = min(traffic_volume / 1000.0, 1.0)
        self.cycle_time = min_cycle + (max_cycle - min_cycle) * normalized_volume
        self.green_time = self.cycle_time * 0.5
        self.red_time = self.cycle_time - self.green_time - self.yellow_time
