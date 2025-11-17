"""
Traffic Management System
Handles incidents, weather, IoT sensors, and dynamic traffic control
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta
import random


class IncidentType(Enum):
    """Types of traffic incidents"""
    ACCIDENT = "accident"
    ROAD_WORK = "road_work"
    LANE_CLOSURE = "lane_closure"
    VEHICLE_BREAKDOWN = "vehicle_breakdown"
    SPECIAL_EVENT = "special_event"
    FLOODING = "flooding"


class WeatherCondition(Enum):
    """Weather conditions"""
    CLEAR = "clear"
    LIGHT_RAIN = "light_rain"
    HEAVY_RAIN = "heavy_rain"
    SNOW = "snow"
    FOG = "fog"
    ICE = "ice"


class SensorType(Enum):
    """Types of IoT sensors"""
    SPEED_CAMERA = "speed_camera"
    TRAFFIC_COUNTER = "traffic_counter"
    WEATHER_STATION = "weather_station"
    PARKING_SENSOR = "parking_sensor"
    CCTV = "cctv"


@dataclass
class TrafficIncident:
    """Represents a traffic incident"""
    id: str
    incident_type: IncidentType
    road_source: int
    road_target: int
    start_time: datetime
    duration_minutes: int
    severity: float  # 0-1, 1 = completely blocks road
    lanes_affected: int = 1
    description: str = ""

    def is_active(self, current_time: datetime) -> bool:
        """Check if incident is currently active"""
        end_time = self.start_time + timedelta(minutes=self.duration_minutes)
        return self.start_time <= current_time <= end_time

    def get_speed_impact(self) -> float:
        """Get impact on speed (reduction factor)"""
        return 1.0 - (self.severity * 0.7)


@dataclass
class IoTSensor:
    """IoT sensor for traffic monitoring"""
    id: str
    sensor_type: SensorType
    location: Tuple[float, float]  # (x, y)
    road_source: Optional[int] = None
    road_target: Optional[int] = None
    last_reading: Optional[float] = None
    last_update: Optional[datetime] = None
    is_operational: bool = True
    battery_level: float = 100.0

    def take_reading(self, true_value: float, noise_level: float = 0.05) -> float:
        """
        Simulate sensor reading with noise

        Args:
            true_value: Actual value
            noise_level: Noise as fraction of value

        Returns:
            Measured value with noise
        """
        if not self.is_operational:
            return None

        # Add Gaussian noise
        noise = np.random.normal(0, true_value * noise_level)
        reading = true_value + noise

        self.last_reading = reading
        self.last_update = datetime.now()

        # Simulate battery drain
        self.battery_level = max(0, self.battery_level - 0.001)
        if self.battery_level == 0:
            self.is_operational = False

        return reading


class WeatherSimulator:
    """Simulates weather conditions"""

    def __init__(self):
        self.current_condition = WeatherCondition.CLEAR
        self.temperature = 20.0  # Celsius
        self.precipitation = 0.0  # mm/hour
        self.visibility = 10000.0  # meters
        self.wind_speed = 5.0  # m/s

    def update(self, dt: float):
        """
        Update weather conditions

        Args:
            dt: Time step in seconds
        """
        # Random weather changes
        if np.random.random() < 0.001 * dt:  # Small chance of change
            self.current_condition = random.choice(list(WeatherCondition))

        # Update based on condition
        if self.current_condition == WeatherCondition.CLEAR:
            self.precipitation = 0.0
            self.visibility = 10000.0
            self.temperature = 15 + np.random.uniform(-5, 15)

        elif self.current_condition == WeatherCondition.LIGHT_RAIN:
            self.precipitation = np.random.uniform(1, 5)
            self.visibility = np.random.uniform(5000, 10000)
            self.temperature = 10 + np.random.uniform(-5, 10)

        elif self.current_condition == WeatherCondition.HEAVY_RAIN:
            self.precipitation = np.random.uniform(10, 50)
            self.visibility = np.random.uniform(1000, 5000)
            self.temperature = 10 + np.random.uniform(-5, 10)

        elif self.current_condition == WeatherCondition.SNOW:
            self.precipitation = np.random.uniform(5, 20)
            self.visibility = np.random.uniform(2000, 8000)
            self.temperature = np.random.uniform(-10, 2)

        elif self.current_condition == WeatherCondition.FOG:
            self.precipitation = 0.0
            self.visibility = np.random.uniform(100, 1000)
            self.temperature = 5 + np.random.uniform(-5, 10)

        elif self.current_condition == WeatherCondition.ICE:
            self.precipitation = np.random.uniform(0, 2)
            self.visibility = np.random.uniform(3000, 8000)
            self.temperature = np.random.uniform(-5, 0)

    def get_speed_impact(self) -> float:
        """Get weather impact on speed (reduction factor)"""
        impact_map = {
            WeatherCondition.CLEAR: 1.0,
            WeatherCondition.LIGHT_RAIN: 0.9,
            WeatherCondition.HEAVY_RAIN: 0.7,
            WeatherCondition.SNOW: 0.6,
            WeatherCondition.FOG: 0.8,
            WeatherCondition.ICE: 0.5
        }
        return impact_map.get(self.current_condition, 1.0)

    def get_status(self) -> Dict:
        """Get current weather status"""
        return {
            'condition': self.current_condition.value,
            'temperature_c': round(self.temperature, 1),
            'precipitation_mm_h': round(self.precipitation, 1),
            'visibility_m': round(self.visibility, 0),
            'wind_speed_ms': round(self.wind_speed, 1)
        }


class TrafficManager:
    """Manages traffic incidents, sensors, and dynamic control"""

    def __init__(self, road_network):
        """
        Args:
            road_network: RoadNetwork instance
        """
        self.network = road_network
        self.incidents: Dict[str, TrafficIncident] = {}
        self.sensors: Dict[str, IoTSensor] = {}
        self.weather = WeatherSimulator()
        self.current_time = datetime.now()

        self.incident_counter = 0
        self.sensor_counter = 0

    def update(self, dt: float):
        """
        Update traffic management system

        Args:
            dt: Time step in seconds
        """
        self.current_time += timedelta(seconds=dt)

        # Update weather
        self.weather.update(dt)

        # Check for expired incidents
        expired = []
        for inc_id, incident in self.incidents.items():
            if not incident.is_active(self.current_time):
                expired.append(inc_id)

                # Reopen road
                self.network.open_road(incident.road_source, incident.road_target)

        for inc_id in expired:
            del self.incidents[inc_id]

        # Random chance of new incident
        if np.random.random() < 0.0001 * dt:  # Very small chance
            self.create_random_incident()

        # Update sensor readings
        self._update_sensors()

    def create_incident(
        self,
        incident_type: IncidentType,
        road_source: int,
        road_target: int,
        duration_minutes: int,
        severity: float = 0.5,
        lanes_affected: int = 1
    ) -> str:
        """
        Create a traffic incident

        Args:
            incident_type: Type of incident
            road_source: Source intersection
            road_target: Target intersection
            duration_minutes: Duration in minutes
            severity: Severity 0-1
            lanes_affected: Number of lanes affected

        Returns:
            Incident ID
        """
        incident_id = f"INC_{self.incident_counter}"
        self.incident_counter += 1

        incident = TrafficIncident(
            id=incident_id,
            incident_type=incident_type,
            road_source=road_source,
            road_target=road_target,
            start_time=self.current_time,
            duration_minutes=duration_minutes,
            severity=severity,
            lanes_affected=lanes_affected,
            description=f"{incident_type.value} on road {road_source}->{road_target}"
        )

        self.incidents[incident_id] = incident

        # Update road status
        if severity >= 0.9:  # Complete closure
            self.network.close_road(road_source, road_target, incident_type.value)
        else:
            # Increase congestion
            road = self.network.get_road(road_source, road_target)
            if road:
                road.current_traffic_density = min(100, road.current_traffic_density + 30)

        return incident_id

    def create_random_incident(self):
        """Create a random incident on the network"""
        roads = self.network.get_all_roads()
        if not roads:
            return

        road = random.choice(roads)

        incident_type = random.choice(list(IncidentType))
        duration = random.randint(15, 180)  # 15 min to 3 hours
        severity = random.uniform(0.3, 0.9)

        self.create_incident(
            incident_type,
            road.source,
            road.target,
            duration,
            severity
        )

    def deploy_sensor(
        self,
        sensor_type: SensorType,
        location: Tuple[float, float],
        road_source: Optional[int] = None,
        road_target: Optional[int] = None
    ) -> str:
        """
        Deploy an IoT sensor

        Args:
            sensor_type: Type of sensor
            location: (x, y) position
            road_source: Associated road source (optional)
            road_target: Associated road target (optional)

        Returns:
            Sensor ID
        """
        sensor_id = f"SENSOR_{self.sensor_counter}"
        self.sensor_counter += 1

        sensor = IoTSensor(
            id=sensor_id,
            sensor_type=sensor_type,
            location=location,
            road_source=road_source,
            road_target=road_target
        )

        self.sensors[sensor_id] = sensor
        return sensor_id

    def deploy_sensors_on_network(self, density: float = 0.3):
        """
        Automatically deploy sensors across the network

        Args:
            density: Proportion of roads to monitor (0-1)
        """
        roads = self.network.get_all_roads()
        num_sensors = int(len(roads) * density)

        selected_roads = random.sample(roads, num_sensors)

        for road in selected_roads:
            # Get midpoint of road
            src_inter = self.network.intersections[road.source]
            tgt_inter = self.network.intersections[road.target]

            location = (
                (src_inter.x + tgt_inter.x) / 2,
                (src_inter.y + tgt_inter.y) / 2
            )

            # Deploy traffic counter
            self.deploy_sensor(
                SensorType.TRAFFIC_COUNTER,
                location,
                road.source,
                road.target
            )

    def _update_sensors(self):
        """Update all sensor readings"""
        for sensor in self.sensors.values():
            if sensor.sensor_type == SensorType.TRAFFIC_COUNTER:
                # Read traffic on associated road
                if sensor.road_source and sensor.road_target:
                    road = self.network.get_road(sensor.road_source, sensor.road_target)
                    if road:
                        true_count = len(road.current_vehicles)
                        sensor.take_reading(true_count, noise_level=0.1)

            elif sensor.sensor_type == SensorType.SPEED_CAMERA:
                # Simulate speed reading
                if sensor.road_source and sensor.road_target:
                    road = self.network.get_road(sensor.road_source, sensor.road_target)
                    if road:
                        avg_speed = road.speed_limit * (1 - road.current_traffic_density / 100)
                        sensor.take_reading(avg_speed, noise_level=0.05)

    def get_active_incidents(self) -> List[TrafficIncident]:
        """Get list of currently active incidents"""
        return [inc for inc in self.incidents.values()
                if inc.is_active(self.current_time)]

    def get_road_conditions(self, source: int, target: int) -> Dict:
        """
        Get comprehensive road conditions

        Args:
            source: Source intersection
            target: Target intersection

        Returns:
            Dictionary of conditions
        """
        road = self.network.get_road(source, target)
        if not road:
            return None

        # Check for incidents
        incidents_on_road = [
            inc for inc in self.get_active_incidents()
            if inc.road_source == source and inc.road_target == target
        ]

        incident_impact = 1.0
        if incidents_on_road:
            incident_impact = min(inc.get_speed_impact() for inc in incidents_on_road)

        # Weather impact
        weather_impact = self.weather.get_speed_impact()

        # Combined impact
        total_impact = incident_impact * weather_impact

        return {
            'road': f"{source} -> {target}",
            'speed_limit': road.speed_limit,
            'effective_speed': road.speed_limit * total_impact,
            'traffic_density': road.current_traffic_density,
            'incidents': len(incidents_on_road),
            'weather_condition': self.weather.current_condition.value,
            'is_closed': road.is_closed,
            'total_speed_reduction': (1 - total_impact) * 100
        }

    def get_statistics(self) -> Dict:
        """Get traffic management statistics"""
        return {
            'active_incidents': len(self.get_active_incidents()),
            'total_incidents': len(self.incidents),
            'active_sensors': sum(1 for s in self.sensors.values() if s.is_operational),
            'total_sensors': len(self.sensors),
            'weather': self.weather.get_status(),
            'current_time': self.current_time.isoformat()
        }
