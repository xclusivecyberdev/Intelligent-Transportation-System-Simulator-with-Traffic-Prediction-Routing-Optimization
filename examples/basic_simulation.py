"""
Basic Simulation Example
Demonstrates core functionality of the ITS Simulator
"""

from simulation.city_generator import CityGenerator
from simulation.simulator import ITSSimulator
from core.vehicles.vehicle_agent import VehicleType
from utils.visualization import TrafficVisualizer
from utils.report_generator import ReportGenerator


def main():
    print("=" * 60)
    print("ITS Simulator - Basic Simulation Example")
    print("=" * 60)

    # Step 1: Generate a city
    print("\n1. Generating city map...")
    generator = CityGenerator(seed=42)
    network = generator.generate_grid_city(width=8, height=8, block_size=150)
    print(f"   Created city with {len(network.intersections)} intersections")
    print(f"   Total road length: {network.get_network_stats()['total_length_km']:.2f} km")

    # Step 2: Create simulator
    print("\n2. Initializing simulator...")
    simulator = ITSSimulator(network, dt=1.0)

    # Step 3: Deploy sensors
    print("\n3. Deploying IoT sensors...")
    simulator.traffic_manager.deploy_sensors_on_network(density=0.3)
    print(f"   Deployed {len(simulator.traffic_manager.sensors)} sensors")

    # Step 4: Spawn vehicles
    print("\n4. Spawning vehicles...")
    simulator.spawn_random_vehicles(20, [
        VehicleType.CAR,
        VehicleType.BUS,
        VehicleType.TRUCK,
        VehicleType.TAXI
    ])
    print(f"   Spawned {len(simulator.vehicles)} vehicles")

    # Step 5: Create some incidents
    print("\n5. Creating traffic incidents...")
    roads = network.get_all_roads()[:3]
    for i, road in enumerate(roads):
        simulator.traffic_manager.create_incident(
            incident_type=['accident', 'road_work', 'lane_closure'][i],
            road_source=road.source,
            road_target=road.target,
            duration_minutes=30,
            severity=0.6
        )
    print(f"   Created {len(simulator.traffic_manager.get_active_incidents())} incidents")

    # Step 6: Run simulation
    print("\n6. Running simulation...")
    print("   Simulating 5 minutes of traffic...")

    for step in range(300):  # 300 seconds = 5 minutes
        simulator.step()

        # Spawn new vehicles periodically
        if step % 30 == 0 and len(simulator.vehicles) < 30:
            simulator.spawn_random_vehicles(2)

        # Progress indicator
        if step % 60 == 0:
            state = simulator.get_state()
            print(f"   Step {step}: {state['active_vehicles']} active, "
                  f"{state['completed_vehicles']} completed")

    # Step 7: Get results
    print("\n7. Simulation Results:")
    print("-" * 60)
    summary = simulator.get_summary()

    print(f"\nVehicles:")
    print(f"  Spawned:    {summary['vehicles']['spawned']}")
    print(f"  Completed:  {summary['vehicles']['completed']}")
    print(f"  Active:     {summary['vehicles']['active']}")

    print(f"\nPerformance:")
    print(f"  Total Distance:  {summary['performance']['total_distance_km']:.2f} km")
    print(f"  Total Fuel:      {summary['performance']['total_fuel_l']:.2f} L")
    print(f"  Avg Speed:       {summary['performance']['avg_speed_kmh']:.2f} km/h")
    print(f"  Avg Trip Time:   {summary['performance']['avg_trip_time_min']:.2f} min")

    print(f"\nTraffic Management:")
    print(f"  Active Incidents: {summary['traffic_management']['active_incidents']}")
    print(f"  Active Sensors:   {summary['traffic_management']['active_sensors']}")
    print(f"  Weather:          {summary['traffic_management']['weather']['condition']}")

    # Step 8: Generate visualizations
    print("\n8. Generating visualizations...")
    visualizer = TrafficVisualizer(simulator)

    try:
        print("   Creating network map...")
        visualizer.plot_network(save_path='outputs/network.png')

        print("   Creating traffic heatmap...")
        visualizer.plot_traffic_heatmap(save_path='outputs/heatmap.png')

        print("   Creating statistics plots...")
        visualizer.plot_statistics(save_path='outputs/statistics.png')

        print("   Creating interactive map...")
        visualizer.create_interactive_map(save_path='outputs/interactive_map.html')
    except Exception as e:
        print(f"   Warning: Visualization error: {e}")
        print("   (This is normal if running without display)")

    # Step 9: Generate reports
    print("\n9. Generating reports...")
    report_gen = ReportGenerator(simulator)
    report_gen.generate_full_report(output_dir='outputs/reports')

    print("\n" + "=" * 60)
    print("Simulation complete! Check the 'outputs' folder for results.")
    print("=" * 60)


if __name__ == '__main__':
    import os
    os.makedirs('outputs/reports', exist_ok=True)
    main()
