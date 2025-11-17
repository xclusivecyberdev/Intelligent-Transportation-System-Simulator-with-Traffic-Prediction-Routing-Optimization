"""
REST API for ITS Simulator
Provides endpoints for external applications to query traffic data, routes, and predictions
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
from typing import Optional
import json

from core.graph.road_network import RoadNetwork, RoadType
from core.vehicles.vehicle_agent import VehicleType
from routing.route_optimizer import RouteOptimizer, RoutePreference
from simulation.simulator import ITSSimulator
from simulation.city_generator import CityGenerator
from ml.traffic_predictor import GradientBoostingTrafficPredictor, TrafficDataGenerator


class ITSApi:
    """API Server for ITS Simulator"""

    def __init__(self, simulator: Optional[ITSSimulator] = None):
        """
        Args:
            simulator: ITSSimulator instance (creates default if None)
        """
        self.app = Flask(__name__)
        CORS(self.app)

        # Initialize simulator if not provided
        if simulator is None:
            # Create default city
            generator = CityGenerator(seed=42)
            network = generator.generate_grid_city(width=10, height=10)
            self.simulator = ITSSimulator(network)
        else:
            self.simulator = simulator

        self.route_optimizer = RouteOptimizer(self.simulator.network)
        self.predictor = None  # Lazy load

        # Setup routes
        self._setup_routes()

    def _setup_routes(self):
        """Setup API endpoints"""

        @self.app.route('/api/health', methods=['GET'])
        def health():
            """Health check endpoint"""
            return jsonify({
                'status': 'healthy',
                'version': '1.0.0',
                'simulator_running': self.simulator.is_running
            })

        @self.app.route('/api/network/stats', methods=['GET'])
        def network_stats():
            """Get network statistics"""
            return jsonify(self.simulator.network.get_network_stats())

        @self.app.route('/api/network/intersections', methods=['GET'])
        def get_intersections():
            """Get all intersections"""
            intersections = []
            for inter_id, inter in self.simulator.network.intersections.items():
                intersections.append({
                    'id': inter_id,
                    'x': inter.x,
                    'y': inter.y,
                    'has_traffic_light': inter.has_traffic_light,
                    'parking_spots': inter.parking_spots,
                    'available_parking': inter.available_parking
                })
            return jsonify(intersections)

        @self.app.route('/api/network/roads', methods=['GET'])
        def get_roads():
            """Get all roads"""
            roads = []
            for (src, tgt), road_list in self.simulator.network.road_segments.items():
                for road in road_list:
                    roads.append({
                        'source': src,
                        'target': tgt,
                        'length': road.length,
                        'speed_limit': road.speed_limit,
                        'lanes': road.lanes,
                        'traffic_density': road.current_traffic_density,
                        'is_closed': road.is_closed,
                        'toll_cost': road.toll_cost
                    })
            return jsonify(roads)

        @self.app.route('/api/route', methods=['POST'])
        def find_route():
            """
            Find optimal route

            Request body:
            {
                "source": int,
                "destination": int,
                "preference": str (optional, default: "fastest")
            }
            """
            data = request.get_json()

            if not data or 'source' not in data or 'destination' not in data:
                return jsonify({'error': 'Missing source or destination'}), 400

            source = data['source']
            destination = data['destination']
            preference_str = data.get('preference', 'fastest')

            try:
                preference = RoutePreference(preference_str)
            except ValueError:
                return jsonify({'error': f'Invalid preference: {preference_str}'}), 400

            result = self.route_optimizer.find_route(source, destination, preference)

            if not result:
                return jsonify({'error': 'No route found'}), 404

            response = {
                'path': result.path,
                'distance_km': result.total_distance / 1000.0,
                'estimated_time_min': result.estimated_time / 60.0,
                'toll_cost': result.total_toll_cost,
                'scenic_score': result.scenic_score,
                'fuel_estimate_l': result.fuel_estimate,
                'alternatives': []
            }

            # Add alternatives
            if result.alternative_routes:
                for alt in result.alternative_routes:
                    response['alternatives'].append({
                        'path': alt.path,
                        'distance_km': alt.total_distance / 1000.0,
                        'estimated_time_min': alt.estimated_time / 60.0,
                        'toll_cost': alt.total_toll_cost
                    })

            return jsonify(response)

        @self.app.route('/api/traffic/current', methods=['GET'])
        def current_traffic():
            """Get current traffic conditions"""
            heatmap = self.simulator.get_traffic_heatmap()

            traffic_data = []
            for (src, tgt), density in heatmap.items():
                traffic_data.append({
                    'source': src,
                    'target': tgt,
                    'density': density,
                    'congestion_level': self._get_congestion_level(density)
                })

            return jsonify(traffic_data)

        @self.app.route('/api/traffic/road/<int:source>/<int:target>', methods=['GET'])
        def road_conditions(source: int, target: int):
            """Get conditions for specific road"""
            conditions = self.simulator.traffic_manager.get_road_conditions(source, target)

            if not conditions:
                return jsonify({'error': 'Road not found'}), 404

            return jsonify(conditions)

        @self.app.route('/api/incidents', methods=['GET'])
        def get_incidents():
            """Get active incidents"""
            incidents = []

            for incident in self.simulator.traffic_manager.get_active_incidents():
                incidents.append({
                    'id': incident.id,
                    'type': incident.incident_type.value,
                    'road': f"{incident.road_source} -> {incident.road_target}",
                    'severity': incident.severity,
                    'description': incident.description,
                    'start_time': incident.start_time.isoformat()
                })

            return jsonify(incidents)

        @self.app.route('/api/weather', methods=['GET'])
        def get_weather():
            """Get current weather"""
            return jsonify(self.simulator.traffic_manager.weather.get_status())

        @self.app.route('/api/vehicles', methods=['GET'])
        def get_vehicles():
            """Get all active vehicles"""
            return jsonify(self.simulator.get_vehicle_positions())

        @self.app.route('/api/vehicles/spawn', methods=['POST'])
        def spawn_vehicle():
            """
            Spawn a new vehicle

            Request body:
            {
                "type": str,
                "source": int (optional),
                "destination": int (optional),
                "preference": str (optional)
            }
            """
            data = request.get_json()

            if not data or 'type' not in data:
                return jsonify({'error': 'Missing vehicle type'}), 400

            try:
                vtype = VehicleType(data['type'])
            except ValueError:
                return jsonify({'error': f'Invalid vehicle type: {data["type"]}'}), 400

            source = data.get('source')
            destination = data.get('destination')
            preference_str = data.get('preference', 'fastest')

            try:
                preference = RoutePreference(preference_str)
            except ValueError:
                preference = RoutePreference.FASTEST

            vehicle_id = self.simulator.spawn_vehicle(vtype, source, destination, preference)

            if not vehicle_id:
                return jsonify({'error': 'Failed to spawn vehicle'}), 500

            return jsonify({'vehicle_id': vehicle_id})

        @self.app.route('/api/simulation/state', methods=['GET'])
        def simulation_state():
            """Get simulation state"""
            return jsonify(self.simulator.get_state())

        @self.app.route('/api/simulation/summary', methods=['GET'])
        def simulation_summary():
            """Get simulation summary"""
            return jsonify(self.simulator.get_summary())

        @self.app.route('/api/simulation/step', methods=['POST'])
        def simulation_step():
            """Execute one simulation step"""
            self.simulator.step()
            return jsonify({'status': 'ok', 'step': self.simulator.step_count})

        @self.app.route('/api/simulation/start', methods=['POST'])
        def start_simulation():
            """Start simulation"""
            data = request.get_json() or {}
            duration = data.get('duration', 3600)  # Default 1 hour

            # Start in background (simplified - in production use threading)
            self.simulator.is_running = True

            return jsonify({
                'status': 'started',
                'duration': duration
            })

        @self.app.route('/api/simulation/stop', methods=['POST'])
        def stop_simulation():
            """Stop simulation"""
            self.simulator.stop()
            return jsonify({'status': 'stopped'})

        @self.app.route('/api/simulation/reset', methods=['POST'])
        def reset_simulation():
            """Reset simulation"""
            self.simulator.reset()
            return jsonify({'status': 'reset'})

        @self.app.route('/api/prediction/traffic', methods=['POST'])
        def predict_traffic():
            """
            Predict future traffic

            Request body:
            {
                "road_source": int,
                "road_target": int,
                "hours_ahead": int (optional, default: 1)
            }
            """
            data = request.get_json()

            if not data:
                return jsonify({'error': 'No data provided'}), 400

            # Simplified prediction (in production, use trained model)
            hours_ahead = data.get('hours_ahead', 1)

            # Generate sample prediction
            predictions = []
            current_time = self.simulator.traffic_manager.current_time

            for h in range(hours_ahead):
                hour = (current_time.hour + h) % 24

                # Simple pattern
                if 7 <= hour <= 9 or 17 <= hour <= 19:
                    density = np.random.uniform(60, 90)
                else:
                    density = np.random.uniform(20, 50)

                predictions.append({
                    'hour': hour,
                    'predicted_density': density,
                    'congestion_level': self._get_congestion_level(density)
                })

            return jsonify(predictions)

        @self.app.route('/api/sensors', methods=['GET'])
        def get_sensors():
            """Get all sensors"""
            sensors = []

            for sensor in self.simulator.traffic_manager.sensors.values():
                sensors.append({
                    'id': sensor.id,
                    'type': sensor.sensor_type.value,
                    'location': sensor.location,
                    'last_reading': sensor.last_reading,
                    'is_operational': sensor.is_operational,
                    'battery_level': sensor.battery_level
                })

            return jsonify(sensors)

        @self.app.route('/api/parking', methods=['GET'])
        def get_parking():
            """Get parking availability"""
            parking_data = []

            for inter_id, inter in self.simulator.network.intersections.items():
                if inter.parking_spots > 0:
                    parking_data.append({
                        'intersection_id': inter_id,
                        'location': (inter.x, inter.y),
                        'total_spots': inter.parking_spots,
                        'available_spots': inter.available_parking,
                        'occupancy_rate': (
                            (inter.parking_spots - inter.available_parking) /
                            inter.parking_spots * 100
                        )
                    })

            return jsonify(parking_data)

    def _get_congestion_level(self, density: float) -> str:
        """Convert density to congestion level"""
        if density < 20:
            return 'free_flow'
        elif density < 40:
            return 'light'
        elif density < 60:
            return 'moderate'
        elif density < 80:
            return 'heavy'
        else:
            return 'severe'

    def run(self, host: str = '0.0.0.0', port: int = 5000, debug: bool = False):
        """
        Run the API server

        Args:
            host: Host address
            port: Port number
            debug: Debug mode
        """
        print(f"Starting ITS API server on {host}:{port}")
        self.app.run(host=host, port=port, debug=debug, threaded=True)


if __name__ == '__main__':
    # Create API with default simulator
    api = ITSApi()
    api.run(debug=True)
