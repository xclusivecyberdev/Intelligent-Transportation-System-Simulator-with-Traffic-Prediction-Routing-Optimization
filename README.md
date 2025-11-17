# Intelligent Transportation System (ITS) Simulator

A comprehensive traffic simulation system that combines machine learning-based traffic prediction, intelligent routing algorithms, and realistic physics-based vehicle simulation. This system provides capabilities similar to Google Maps traffic prediction, Waze routing optimization, and SUMO traffic simulation.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Features

### 🗺️ Virtual City Generation
- **Grid City Layout**: Manhattan-style grid with customizable dimensions
- **Radial City Layout**: Hub-and-spoke design (Paris-style)
- **Organic City Layout**: Natural/irregular road networks
- **Custom Map Import**: Load your own city maps from JSON
- Graph-based road network with realistic intersections, traffic lights, and road hierarchies

### 🚗 Vehicle Simulation
- **Multiple Vehicle Types**: Cars, buses, trucks, ambulances, fire trucks, police, taxis, delivery vans, motorcycles
- **Physics-Based Movement**: Realistic acceleration, braking, turning, and lane-changing
- **Priority System**: Emergency vehicles with traffic rule exemptions
- **Intelligent Driver Model (IDM)**: Industry-standard car-following behavior
- **Real-time Position Tracking**: Monitor all vehicles in the simulation

### 🧠 Machine Learning Traffic Prediction
- **LSTM Neural Networks**: Time-series forecasting for traffic patterns
- **Facebook Prophet**: Seasonal traffic prediction with trend analysis
- **Gradient Boosting**: Feature-rich prediction with interpretability
- **Historical Pattern Learning**: Time-of-day, day-of-week, seasonal trends
- **Incident Impact Prediction**: Forecast congestion from accidents and closures

### 🛣️ Advanced Routing Engine
- **A* Pathfinding**: Heuristic-based optimal routing
- **Dijkstra's Algorithm**: Guaranteed shortest path computation
- **Multi-Objective Optimization**: Balance speed, distance, cost, and scenery
- **Route Preferences**:
  - Fastest route
  - Shortest distance
  - Most scenic
  - Toll-free
  - Fuel-efficient
  - Least congested
- **Dynamic Rerouting**: Real-time adaptation to traffic conditions
- **Alternative Routes**: Multiple options with trade-off analysis

### 🚦 Traffic Management
- **Incident Simulation**: Accidents, road work, lane closures, breakdowns, flooding
- **Weather System**: Rain, snow, fog, ice with realistic impact on driving
- **IoT Sensors**: Speed cameras, traffic counters, weather stations, parking sensors
- **Adaptive Traffic Lights**: Cycle timing based on traffic volume
- **Real-time Monitoring**: Live traffic density and congestion tracking

### 📊 Visualization & Reporting
- **Network Visualization**: Interactive maps with traffic heatmaps
- **Real-time Animation**: Watch vehicles move through the city
- **Statistical Dashboards**: Performance metrics and analytics
- **Interactive HTML Maps**: Plotly-based exploration
- **Comprehensive Reports**: JSON, CSV, and HTML export formats
- **Performance Metrics**: Throughput, efficiency, reliability, network health

### 🌐 REST API
- **External Integration**: Query routes, traffic, and predictions
- **Vehicle Management**: Spawn and control vehicles programmatically
- **Live Data Access**: Current traffic, weather, incidents, parking
- **Simulation Control**: Start, stop, step through simulation
- **Prediction Endpoints**: Get ML-based traffic forecasts

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Quick Start

1. **Clone the repository**
```bash
git clone <repository-url>
cd Intelligent-Transportation-System-Simulator-with-Traffic-Prediction-Routing-Optimization
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run a basic simulation**
```bash
python examples/basic_simulation.py
```

## Usage Examples

### Basic Simulation

```python
from simulation.city_generator import CityGenerator
from simulation.simulator import ITSSimulator
from core.vehicles.vehicle_agent import VehicleType

# Generate a city
generator = CityGenerator(seed=42)
network = generator.generate_grid_city(width=10, height=10)

# Create simulator
simulator = ITSSimulator(network, dt=1.0)

# Spawn vehicles
simulator.spawn_vehicle(VehicleType.CAR)
simulator.spawn_vehicle(VehicleType.BUS)
simulator.spawn_vehicle(VehicleType.AMBULANCE)

# Run simulation
for _ in range(300):  # 5 minutes
    simulator.step()

# Get results
summary = simulator.get_summary()
print(f"Completed trips: {summary['vehicles']['completed']}")
print(f"Average speed: {summary['performance']['avg_speed_kmh']:.2f} km/h")
```

### Finding Optimal Routes

```python
from routing.route_optimizer import RouteOptimizer, RoutePreference

optimizer = RouteOptimizer(network)

# Find fastest route
result = optimizer.find_route(
    source=0,
    destination=50,
    preference=RoutePreference.FASTEST
)

print(f"Distance: {result.total_distance/1000:.2f} km")
print(f"Time: {result.estimated_time/60:.2f} minutes")
print(f"Path: {result.path}")

# Get alternatives
for i, alt in enumerate(result.alternative_routes, 1):
    print(f"Alternative {i}: {alt.total_distance/1000:.2f} km, "
          f"{alt.estimated_time/60:.2f} min")
```

### Traffic Prediction

```python
from ml.traffic_predictor import GradientBoostingTrafficPredictor, TrafficDataGenerator

# Generate training data
data_gen = TrafficDataGenerator()
df = data_gen.generate_historical_data(num_days=90)

# Train model
predictor = GradientBoostingTrafficPredictor()
metrics = predictor.train(df)

print(f"R² Score: {metrics['r2']:.3f}")
print(f"RMSE: {metrics['rmse']:.2f}")

# Make predictions
predictions = predictor.predict(test_data)
```

### Using the REST API

```python
import requests

# Start API server first: python -m api.its_api

# Find route
response = requests.post('http://localhost:5000/api/route', json={
    'source': 0,
    'destination': 10,
    'preference': 'fastest'
})

route = response.json()
print(f"Distance: {route['distance_km']:.2f} km")
print(f"Time: {route['estimated_time_min']:.2f} min")

# Get current traffic
traffic = requests.get('http://localhost:5000/api/traffic/current').json()

# Spawn vehicle
vehicle = requests.post('http://localhost:5000/api/vehicles/spawn', json={
    'type': 'car'
}).json()
```

### Visualization

```python
from utils.visualization import TrafficVisualizer
from utils.report_generator import ReportGenerator

# Create visualizations
visualizer = TrafficVisualizer(simulator)
visualizer.plot_network(save_path='network.png')
visualizer.plot_traffic_heatmap(save_path='heatmap.png')
visualizer.create_interactive_map(save_path='map.html')

# Generate reports
report_gen = ReportGenerator(simulator)
report_gen.generate_full_report(output_dir='reports')
```

## Project Structure

```
├── core/
│   ├── graph/              # Road network graph
│   │   └── road_network.py
│   ├── vehicles/           # Vehicle agents
│   │   └── vehicle_agent.py
│   └── physics/            # Physics simulation
│       └── vehicle_physics.py
├── ml/
│   └── traffic_predictor.py  # ML models
├── routing/
│   └── route_optimizer.py    # Routing algorithms
├── simulation/
│   ├── city_generator.py     # City map generation
│   ├── simulator.py          # Main simulator
│   └── traffic_manager.py    # Traffic management
├── api/
│   └── its_api.py            # REST API
├── utils/
│   ├── visualization.py      # Plotting utilities
│   └── report_generator.py   # Report generation
├── examples/
│   ├── basic_simulation.py
│   ├── ml_prediction_demo.py
│   └── api_demo.py
└── requirements.txt
```

## Architecture

### Core Components

1. **Road Network (Graph-Based)**
   - NetworkX MultiDiGraph for flexible routing
   - Nodes: Intersections with traffic lights, parking
   - Edges: Road segments with lanes, speed limits, tolls

2. **Vehicle Agents**
   - Autonomous decision-making
   - Type-specific behaviors and priorities
   - Real-time route following and adaptation

3. **Physics Engine**
   - Intelligent Driver Model (IDM)
   - Car-following behavior
   - Weather and gradient effects
   - Fuel consumption estimation

4. **Traffic Manager**
   - Incident simulation and handling
   - IoT sensor network
   - Weather simulation
   - Dynamic traffic control

5. **ML Prediction Models**
   - LSTM for sequence prediction
   - Prophet for seasonal patterns
   - Gradient Boosting for feature importance

6. **Routing Engine**
   - Multiple algorithms (A*, Dijkstra)
   - Multi-objective optimization
   - Real-time rerouting

## API Endpoints

### Network Information
- `GET /api/network/stats` - Network statistics
- `GET /api/network/intersections` - All intersections
- `GET /api/network/roads` - All road segments

### Routing
- `POST /api/route` - Find optimal route
  ```json
  {
    "source": 0,
    "destination": 10,
    "preference": "fastest"
  }
  ```

### Traffic
- `GET /api/traffic/current` - Current traffic conditions
- `GET /api/traffic/road/<source>/<target>` - Specific road conditions
- `POST /api/prediction/traffic` - Traffic predictions

### Vehicles
- `GET /api/vehicles` - All active vehicles
- `POST /api/vehicles/spawn` - Spawn new vehicle

### Incidents & Sensors
- `GET /api/incidents` - Active incidents
- `GET /api/sensors` - IoT sensor data
- `GET /api/weather` - Current weather
- `GET /api/parking` - Parking availability

### Simulation Control
- `GET /api/simulation/state` - Current state
- `GET /api/simulation/summary` - Summary statistics
- `POST /api/simulation/step` - Execute one step
- `POST /api/simulation/start` - Start simulation
- `POST /api/simulation/stop` - Stop simulation

## Performance Metrics

The simulator tracks comprehensive performance metrics:

- **Throughput**: Vehicles per hour, completion rate
- **Efficiency**: Fuel per km, average speed
- **Reliability**: Stops per trip, rerouting frequency
- **Network Health**: Congestion percentage, incident rate

## Advanced Features

### Custom City Maps

```python
# Save generated city
generator.save_to_file('my_city.json')

# Load custom city
network = CityGenerator.load_from_file('my_city.json')
```

### Incident Management

```python
# Create accident
simulator.traffic_manager.create_incident(
    incident_type=IncidentType.ACCIDENT,
    road_source=5,
    road_target=10,
    duration_minutes=45,
    severity=0.8
)

# Close road for construction
network.close_road(5, 10, reason="road_work")
```

### IoT Sensor Deployment

```python
# Deploy sensors automatically
simulator.traffic_manager.deploy_sensors_on_network(density=0.3)

# Manual sensor deployment
simulator.traffic_manager.deploy_sensor(
    SensorType.SPEED_CAMERA,
    location=(100, 200),
    road_source=5,
    road_target=10
)
```

## Algorithm Documentation

### Intelligent Driver Model (IDM)

The simulation uses the IDM for realistic car-following:

```
a = a_max * [1 - (v/v_desired)^δ - (s*/s)²]

where:
s* = s_0 + v*T + (v*Δv)/(2√(a*b))
```

- `v`: Current speed
- `v_desired`: Desired speed
- `s`: Current gap
- `s_0`: Minimum gap
- `T`: Time headway
- `Δv`: Speed difference to lead vehicle

### A* Pathfinding

Priority queue-based search with heuristic:

```
f(n) = g(n) + h(n)

where:
g(n) = cost from start to n
h(n) = estimated cost from n to goal (Euclidean distance)
```

### Traffic Prediction Features

The Gradient Boosting model uses:
- Hour of day
- Day of week
- Month
- Is weekend
- Is rush hour
- Traffic lag features (1, 2, 3, 6, 12, 24 steps)
- Rolling statistics (mean, std)

## Contributing

Contributions are welcome! Key areas for enhancement:

- Additional ML models (Transformers, Graph Neural Networks)
- Real-world map import (OpenStreetMap integration)
- Multi-modal transport (pedestrians, bikes, trains)
- Charging station simulation for EVs
- V2V and V2I communication
- Reinforcement learning for traffic light control

## License

MIT License - see LICENSE file for details

## Acknowledgments

- Intelligent Driver Model by Treiber et al.
- NetworkX for graph algorithms
- Facebook Prophet for time series forecasting
- scikit-learn for ML infrastructure

## Citation

If you use this simulator in research, please cite:

```bibtex
@software{its_simulator,
  title = {Intelligent Transportation System Simulator},
  author = {ITS Simulator Team},
  year = {2025},
  url = {https://github.com/your-repo/its-simulator}
}
```

## Support

For issues, questions, or contributions:
- Open an issue on GitHub
- Check the examples/ directory for usage patterns
- Review the API documentation above

---

**Built with ❤️ for smarter cities and better traffic management**
