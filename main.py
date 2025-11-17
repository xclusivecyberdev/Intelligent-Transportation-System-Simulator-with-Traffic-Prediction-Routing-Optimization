#!/usr/bin/env python3
"""
ITS Simulator - Main Entry Point
Provides CLI interface to run the simulator
"""

import argparse
import sys
from pathlib import Path

from simulation.city_generator import CityGenerator
from simulation.simulator import ITSSimulator
from core.vehicles.vehicle_agent import VehicleType
from utils.visualization import TrafficVisualizer
from utils.report_generator import ReportGenerator
from api.its_api import ITSApi


def run_simulation(args):
    """Run basic simulation"""
    print("Starting ITS Simulator...")

    # Generate or load city
    if args.map_file:
        print(f"Loading city from {args.map_file}")
        network = CityGenerator.load_from_file(args.map_file)
    else:
        print(f"Generating {args.city_type} city...")
        generator = CityGenerator(seed=args.seed)

        if args.city_type == 'grid':
            network = generator.generate_grid_city(
                width=args.width,
                height=args.height,
                block_size=args.block_size
            )
        elif args.city_type == 'radial':
            network = generator.generate_radial_city(
                num_rings=args.rings,
                num_spokes=args.spokes
            )
        else:  # organic
            network = generator.generate_organic_city(
                num_intersections=args.intersections
            )

    print(f"City created: {len(network.intersections)} intersections, "
          f"{len(network.get_all_roads())} roads")

    # Create simulator
    simulator = ITSSimulator(network, dt=args.dt)

    # Deploy sensors
    if args.sensors:
        simulator.traffic_manager.deploy_sensors_on_network(density=0.3)
        print(f"Deployed {len(simulator.traffic_manager.sensors)} sensors")

    # Spawn initial vehicles
    print(f"Spawning {args.vehicles} vehicles...")
    simulator.spawn_random_vehicles(args.vehicles)

    # Create incidents
    if args.incidents > 0:
        roads = network.get_all_roads()[:args.incidents]
        for road in roads:
            simulator.traffic_manager.create_incident(
                'accident',
                road.source,
                road.target,
                duration_minutes=30,
                severity=0.6
            )
        print(f"Created {args.incidents} incidents")

    # Run simulation
    print(f"Running simulation for {args.duration} seconds...")
    steps = int(args.duration / args.dt)

    for step in range(steps):
        simulator.step()

        # Spawn new vehicles periodically
        if step % 30 == 0 and len(simulator.vehicles) < args.vehicles * 2:
            simulator.spawn_random_vehicles(2)

        # Progress
        if args.verbose and step % 100 == 0:
            print(f"Step {step}/{steps}: {len(simulator.vehicles)} active vehicles")

    # Results
    print("\nSimulation Complete!")
    summary = simulator.get_summary()

    print(f"\nResults:")
    print(f"  Vehicles spawned: {summary['vehicles']['spawned']}")
    print(f"  Vehicles completed: {summary['vehicles']['completed']}")
    print(f"  Avg speed: {summary['performance']['avg_speed_kmh']:.2f} km/h")
    print(f"  Total distance: {summary['performance']['total_distance_km']:.2f} km")

    # Generate outputs
    if args.output:
        Path(args.output).mkdir(parents=True, exist_ok=True)

        if args.visualize:
            print(f"\nGenerating visualizations in {args.output}/...")
            visualizer = TrafficVisualizer(simulator)
            try:
                visualizer.plot_network(save_path=f'{args.output}/network.png')
                visualizer.plot_traffic_heatmap(save_path=f'{args.output}/heatmap.png')
                visualizer.plot_statistics(save_path=f'{args.output}/stats.png')
                visualizer.create_interactive_map(save_path=f'{args.output}/map.html')
            except Exception as e:
                print(f"Visualization warning: {e}")

        if args.report:
            print(f"Generating reports in {args.output}/reports/...")
            report_gen = ReportGenerator(simulator)
            report_gen.generate_full_report(output_dir=f'{args.output}/reports')

    print("\nDone!")


def run_api(args):
    """Run API server"""
    print("Starting ITS API Server...")

    # Generate city
    generator = CityGenerator(seed=42)
    network = generator.generate_grid_city(width=10, height=10)

    # Create simulator
    simulator = ITSSimulator(network)

    # Start API
    api = ITSApi(simulator)
    api.run(host=args.host, port=args.port, debug=args.debug)


def main():
    parser = argparse.ArgumentParser(
        description='Intelligent Transportation System Simulator',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run basic simulation
  python main.py simulate --vehicles 50 --duration 300

  # Generate radial city and save results
  python main.py simulate --city-type radial --output results --visualize --report

  # Run API server
  python main.py api --port 5000

  # Load custom map
  python main.py simulate --map-file my_city.json --vehicles 100
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Simulate command
    sim_parser = subparsers.add_parser('simulate', help='Run traffic simulation')

    # City generation
    sim_parser.add_argument('--city-type', choices=['grid', 'radial', 'organic'],
                           default='grid', help='Type of city to generate')
    sim_parser.add_argument('--width', type=int, default=10, help='Grid width')
    sim_parser.add_argument('--height', type=int, default=10, help='Grid height')
    sim_parser.add_argument('--block-size', type=float, default=150, help='Block size (meters)')
    sim_parser.add_argument('--rings', type=int, default=5, help='Radial rings')
    sim_parser.add_argument('--spokes', type=int, default=8, help='Radial spokes')
    sim_parser.add_argument('--intersections', type=int, default=100,
                           help='Organic city intersections')
    sim_parser.add_argument('--map-file', type=str, help='Load city from file')
    sim_parser.add_argument('--seed', type=int, default=42, help='Random seed')

    # Simulation parameters
    sim_parser.add_argument('--vehicles', type=int, default=20, help='Initial vehicle count')
    sim_parser.add_argument('--duration', type=float, default=300, help='Simulation duration (seconds)')
    sim_parser.add_argument('--dt', type=float, default=1.0, help='Time step (seconds)')
    sim_parser.add_argument('--sensors', action='store_true', help='Deploy IoT sensors')
    sim_parser.add_argument('--incidents', type=int, default=0, help='Number of incidents')

    # Output options
    sim_parser.add_argument('--output', type=str, default='outputs', help='Output directory')
    sim_parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
    sim_parser.add_argument('--report', action='store_true', help='Generate reports')
    sim_parser.add_argument('--verbose', action='store_true', help='Verbose output')

    # API command
    api_parser = subparsers.add_parser('api', help='Run API server')
    api_parser.add_argument('--host', type=str, default='0.0.0.0', help='Host address')
    api_parser.add_argument('--port', type=int, default=5000, help='Port number')
    api_parser.add_argument('--debug', action='store_true', help='Debug mode')

    args = parser.parse_args()

    if args.command == 'simulate':
        run_simulation(args)
    elif args.command == 'api':
        run_api(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
