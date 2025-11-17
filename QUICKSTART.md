# Quick Start Guide

Get up and running with the ITS Simulator in minutes!

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd Intelligent-Transportation-System-Simulator-with-Traffic-Prediction-Routing-Optimization

# Install dependencies
pip install -r requirements.txt
```

## 5-Minute Tutorial

### 1. Run a Basic Simulation

```bash
python main.py simulate --vehicles 30 --duration 300 --visualize --report
```

This will:
- Generate a 10x10 grid city
- Spawn 30 vehicles
- Simulate 5 minutes of traffic
- Create visualizations in `outputs/`
- Generate comprehensive reports

### 2. Try Different City Types

```bash
# Radial city (hub-and-spoke like Paris)
python main.py simulate --city-type radial --vehicles 50

# Organic city (irregular roads)
python main.py simulate --city-type organic --vehicles 40
```

### 3. Start the API Server

```bash
# Terminal 1: Start the server
python main.py api --port 5000

# Terminal 2: Test the API
python examples/api_demo.py
```

### 4. Run Example Scripts

```bash
# Basic simulation with all features
python examples/basic_simulation.py

# Machine learning prediction demo
python examples/ml_prediction_demo.py
```

## Common Use Cases

### Traffic Prediction

```python
from ml.traffic_predictor import GradientBoostingTrafficPredictor, TrafficDataGenerator

# Generate data
generator = TrafficDataGenerator()
df = generator.generate_historical_data(num_days=90)

# Train model
predictor = GradientBoostingTrafficPredictor()
metrics = predictor.train(df)

print(f"Model R² Score: {metrics['r2']:.3f}")
```

### Route Finding

```python
from simulation.city_generator import CityGenerator
from routing.route_optimizer import RouteOptimizer, RoutePreference

# Create city
generator = CityGenerator()
network = generator.generate_grid_city(width=15, height=15)

# Find routes
optimizer = RouteOptimizer(network)

# Fastest route
fastest = optimizer.find_route(0, 50, RoutePreference.FASTEST)
print(f"Fastest: {fastest.estimated_time/60:.1f} min")

# Shortest route
shortest = optimizer.find_route(0, 50, RoutePreference.SHORTEST)
print(f"Shortest: {shortest.total_distance/1000:.1f} km")

# Scenic route
scenic = optimizer.find_route(0, 50, RoutePreference.SCENIC)
print(f"Scenic score: {scenic.scenic_score:.1f}/10")
```

### Adding Traffic Incidents

```python
from simulation.simulator import ITSSimulator
from simulation.traffic_manager import IncidentType

# Create simulator
simulator = ITSSimulator(network)

# Add accident
simulator.traffic_manager.create_incident(
    IncidentType.ACCIDENT,
    road_source=5,
    road_target=10,
    duration_minutes=60,
    severity=0.8  # 80% impact
)

# Close road for construction
network.close_road(15, 20, reason="road_work")
```

### Visualize Results

```python
from utils.visualization import TrafficVisualizer
from utils.report_generator import ReportGenerator

# After running simulation
visualizer = TrafficVisualizer(simulator)

# Create plots
visualizer.plot_network(save_path='network.png')
visualizer.plot_traffic_heatmap(save_path='heatmap.png')
visualizer.create_interactive_map(save_path='map.html')

# Generate reports
report = ReportGenerator(simulator)
report.generate_full_report(output_dir='my_reports')
```

## API Examples

### Get Traffic Conditions

```bash
curl http://localhost:5000/api/traffic/current
```

### Find Route

```bash
curl -X POST http://localhost:5000/api/route \
  -H "Content-Type: application/json" \
  -d '{
    "source": 0,
    "destination": 20,
    "preference": "fastest"
  }'
```

### Spawn Vehicle

```bash
curl -X POST http://localhost:5000/api/vehicles/spawn \
  -H "Content-Type: application/json" \
  -d '{
    "type": "car",
    "preference": "toll_free"
  }'
```

### Get Weather

```bash
curl http://localhost:5000/api/weather
```

## Command Line Options

### Simulation

```bash
python main.py simulate [OPTIONS]

Options:
  --city-type {grid,radial,organic}  City layout type
  --width INT                        Grid width (default: 10)
  --height INT                       Grid height (default: 10)
  --vehicles INT                     Number of vehicles (default: 20)
  --duration FLOAT                   Simulation time in seconds (default: 300)
  --sensors                          Deploy IoT sensors
  --incidents INT                    Number of incidents to create
  --visualize                        Generate visualizations
  --report                           Generate reports
  --output DIR                       Output directory (default: outputs)
  --verbose                          Show detailed progress
```

### API Server

```bash
python main.py api [OPTIONS]

Options:
  --host TEXT       Host address (default: 0.0.0.0)
  --port INT        Port number (default: 5000)
  --debug           Enable debug mode
```

## Output Files

After running a simulation with `--visualize --report`, you'll find:

```
outputs/
├── network.png              # Road network visualization
├── heatmap.png             # Traffic density heatmap
├── statistics.png          # Performance statistics
├── interactive_map.html    # Interactive traffic map
└── reports/
    ├── summary.json        # Overall summary
    ├── trips.csv          # Individual trip data
    ├── traffic.csv        # Road-level traffic data
    ├── metrics.json       # Performance metrics
    └── report.html        # Interactive HTML report
```

## Tips & Tricks

1. **Increase Performance**: Use larger `--dt` values (e.g., 2.0 or 5.0) for faster simulation
2. **More Realistic Traffic**: Add `--sensors --incidents 5` for dynamic conditions
3. **Large Simulations**: For cities with 100+ intersections, reduce vehicle count initially
4. **Custom Maps**: Save generated cities with `generator.save_to_file('city.json')`
5. **Real-time Monitoring**: Use the API to monitor simulation in real-time

## Troubleshooting

**Import errors?**
```bash
# Make sure you're in the project directory
pip install -r requirements.txt
```

**Visualization not working?**
- This is normal when running without a display (e.g., on a server)
- Reports and data exports will still work
- Use `create_interactive_map()` for browser-based visualization

**API connection refused?**
```bash
# Make sure the API server is running
python main.py api
```

**Out of memory?**
- Reduce vehicle count
- Reduce simulation duration
- Use smaller city (fewer intersections)

## Next Steps

1. Read the full [README.md](README.md) for detailed documentation
2. Explore the [examples/](examples/) directory
3. Check the API documentation in README
4. Try custom city layouts
5. Train your own ML models with real data

## Support

- Check existing examples in `examples/`
- Review API endpoints in README
- Open an issue on GitHub

Happy simulating! 🚗🚦📊
