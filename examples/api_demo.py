"""
API Demo
Demonstrates REST API usage and external application integration
"""

import requests
import json
import time
from threading import Thread


API_BASE_URL = "http://localhost:5000/api"


def test_api():
    """Test various API endpoints"""

    print("=" * 60)
    print("ITS Simulator - API Demo")
    print("=" * 60)

    print("\nNOTE: Make sure the API server is running!")
    print("Run: python -m api.its_api")
    print("\nTesting API endpoints...")

    # Test health
    print("\n1. Health Check")
    try:
        response = requests.get(f"{API_BASE_URL}/health")
        print(f"   Status: {response.status_code}")
        print(f"   Data: {response.json()}")
    except Exception as e:
        print(f"   Error: {e}")
        print("   Is the API server running?")
        return

    # Get network stats
    print("\n2. Network Statistics")
    response = requests.get(f"{API_BASE_URL}/network/stats")
    stats = response.json()
    print(f"   Intersections: {stats['num_intersections']}")
    print(f"   Roads: {stats['num_roads']}")
    print(f"   Total Length: {stats['total_length_km']:.2f} km")

    # Get intersections
    print("\n3. Get Intersections")
    response = requests.get(f"{API_BASE_URL}/network/intersections")
    intersections = response.json()
    print(f"   Total intersections: {len(intersections)}")
    if intersections:
        print(f"   First intersection: {intersections[0]}")

    # Find route
    print("\n4. Find Optimal Route")
    route_request = {
        "source": 0,
        "destination": 10,
        "preference": "fastest"
    }
    response = requests.post(f"{API_BASE_URL}/route", json=route_request)
    route = response.json()

    if 'error' not in route:
        print(f"   Path: {route['path']}")
        print(f"   Distance: {route['distance_km']:.2f} km")
        print(f"   Estimated Time: {route['estimated_time_min']:.2f} min")
        print(f"   Alternatives: {len(route['alternatives'])}")
    else:
        print(f"   Error: {route['error']}")

    # Spawn vehicle
    print("\n5. Spawn Vehicle")
    vehicle_request = {
        "type": "car",
        "preference": "fastest"
    }
    response = requests.post(f"{API_BASE_URL}/vehicles/spawn", json=vehicle_request)
    vehicle = response.json()
    print(f"   Vehicle ID: {vehicle.get('vehicle_id', 'Error')}")

    # Get weather
    print("\n6. Current Weather")
    response = requests.get(f"{API_BASE_URL}/weather")
    weather = response.json()
    print(f"   Condition: {weather['condition']}")
    print(f"   Temperature: {weather['temperature_c']}°C")
    print(f"   Visibility: {weather['visibility_m']}m")

    # Get incidents
    print("\n7. Active Incidents")
    response = requests.get(f"{API_BASE_URL}/incidents")
    incidents = response.json()
    print(f"   Active incidents: {len(incidents)}")
    if incidents:
        print(f"   Example: {incidents[0]}")

    # Run simulation steps
    print("\n8. Running simulation steps...")
    for i in range(5):
        response = requests.post(f"{API_BASE_URL}/simulation/step")
        result = response.json()
        print(f"   Step {result['step']} completed")
        time.sleep(0.5)

    # Get current traffic
    print("\n9. Current Traffic Conditions")
    response = requests.get(f"{API_BASE_URL}/traffic/current")
    traffic = response.json()
    print(f"   Monitored roads: {len(traffic)}")

    # Show top 5 most congested
    sorted_traffic = sorted(traffic, key=lambda x: x['density'], reverse=True)[:5]
    print("\n   Top 5 Congested Roads:")
    for i, road in enumerate(sorted_traffic, 1):
        print(f"   {i}. Road {road['source']}->{road['target']}: "
              f"Density {road['density']:.1f} ({road['congestion_level']})")

    # Get simulation summary
    print("\n10. Simulation Summary")
    response = requests.get(f"{API_BASE_URL}/simulation/summary")
    summary = response.json()

    print(f"   Simulation Time: {summary['simulation_time']:.0f}s")
    print(f"   Total Steps: {summary['total_steps']}")
    print(f"   Vehicles Spawned: {summary['vehicles']['spawned']}")
    print(f"   Vehicles Completed: {summary['vehicles']['completed']}")

    # Get parking info
    print("\n11. Parking Availability")
    response = requests.get(f"{API_BASE_URL}/parking")
    parking = response.json()
    print(f"   Parking locations: {len(parking)}")

    if parking:
        available = sum(p['available_spots'] for p in parking)
        total = sum(p['total_spots'] for p in parking)
        print(f"   Available spots: {available}/{total}")

    # Traffic prediction
    print("\n12. Traffic Prediction")
    pred_request = {
        "road_source": 0,
        "road_target": 1,
        "hours_ahead": 3
    }
    response = requests.post(f"{API_BASE_URL}/prediction/traffic", json=pred_request)
    predictions = response.json()

    if isinstance(predictions, list):
        print(f"   Predictions for next {len(predictions)} hours:")
        for pred in predictions:
            print(f"   Hour {pred['hour']}: Density {pred['predicted_density']:.1f} "
                  f"({pred['congestion_level']})")

    print("\n" + "=" * 60)
    print("API demo complete!")
    print("=" * 60)


if __name__ == '__main__':
    test_api()
