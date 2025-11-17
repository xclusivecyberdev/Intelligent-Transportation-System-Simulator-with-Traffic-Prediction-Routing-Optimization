"""
Report Generation
Creates comprehensive reports from simulation data
"""

import json
import csv
from datetime import datetime
from typing import Dict, List, Optional
import pandas as pd
from pathlib import Path


class ReportGenerator:
    """Generate reports from simulation data"""

    def __init__(self, simulator):
        """
        Args:
            simulator: ITSSimulator instance
        """
        self.simulator = simulator

    def generate_summary_report(self, filepath: str = 'simulation_report.json'):
        """
        Generate JSON summary report

        Args:
            filepath: Output file path
        """
        summary = self.simulator.get_summary()

        # Add timestamp
        summary['report_generated_at'] = datetime.now().isoformat()

        # Add detailed statistics
        summary['detailed_stats'] = {
            'network': self._get_network_details(),
            'traffic': self._get_traffic_details(),
            'vehicles': self._get_vehicle_details(),
            'incidents': self._get_incident_details()
        }

        # Write to file
        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"Summary report saved to {filepath}")

    def _get_network_details(self) -> Dict:
        """Get detailed network statistics"""
        network = self.simulator.network
        roads = network.get_all_roads()

        road_types = {}
        for road in roads:
            rtype = road.road_type.value
            road_types[rtype] = road_types.get(rtype, 0) + 1

        return {
            'total_intersections': len(network.intersections),
            'total_roads': len(roads),
            'total_length_km': sum(r.length for r in roads) / 1000.0,
            'roads_by_type': road_types,
            'avg_lanes': sum(r.lanes for r in roads) / len(roads) if roads else 0,
            'toll_roads': sum(1 for r in roads if r.toll_cost > 0),
            'closed_roads': sum(1 for r in roads if r.is_closed)
        }

    def _get_traffic_details(self) -> Dict:
        """Get detailed traffic statistics"""
        heatmap = self.simulator.get_traffic_heatmap()

        densities = list(heatmap.values())

        return {
            'avg_density': sum(densities) / len(densities) if densities else 0,
            'max_density': max(densities) if densities else 0,
            'min_density': min(densities) if densities else 0,
            'congested_roads': sum(1 for d in densities if d > 60),
            'free_flow_roads': sum(1 for d in densities if d < 20)
        }

    def _get_vehicle_details(self) -> Dict:
        """Get detailed vehicle statistics"""
        completed = self.simulator.completed_vehicles

        if not completed:
            return {
                'total_completed': 0
            }

        total_distance = sum(v.total_distance for v in completed)
        total_time = sum(v.total_travel_time for v in completed)
        total_fuel = sum(v.fuel_consumed for v in completed)

        # Group by type
        by_type = {}
        for vehicle in completed:
            vtype = vehicle.vehicle_type.value
            if vtype not in by_type:
                by_type[vtype] = {
                    'count': 0,
                    'total_distance': 0,
                    'total_fuel': 0
                }

            by_type[vtype]['count'] += 1
            by_type[vtype]['total_distance'] += vehicle.total_distance
            by_type[vtype]['total_fuel'] += vehicle.fuel_consumed

        return {
            'total_completed': len(completed),
            'total_distance_km': total_distance / 1000.0,
            'total_time_hours': total_time / 3600.0,
            'total_fuel_liters': total_fuel,
            'avg_distance_km': (total_distance / len(completed)) / 1000.0,
            'avg_time_min': (total_time / len(completed)) / 60.0,
            'avg_fuel_l': total_fuel / len(completed),
            'avg_speed_kmh': (total_distance / total_time) * 3.6 if total_time > 0 else 0,
            'by_vehicle_type': by_type
        }

    def _get_incident_details(self) -> Dict:
        """Get detailed incident statistics"""
        active_incidents = self.simulator.traffic_manager.get_active_incidents()

        by_type = {}
        for incident in active_incidents:
            itype = incident.incident_type.value
            by_type[itype] = by_type.get(itype, 0) + 1

        return {
            'total_active': len(active_incidents),
            'by_type': by_type,
            'avg_severity': (sum(i.severity for i in active_incidents) / len(active_incidents)
                           if active_incidents else 0)
        }

    def export_trip_data_csv(self, filepath: str = 'trip_data.csv'):
        """
        Export trip data to CSV

        Args:
            filepath: Output file path
        """
        trips = self.simulator.export_trip_data()

        if not trips:
            print("No trip data to export")
            return

        df = pd.DataFrame(trips)
        df.to_csv(filepath, index=False)

        print(f"Trip data exported to {filepath}")

    def export_traffic_data_csv(self, filepath: str = 'traffic_data.csv'):
        """
        Export traffic data to CSV

        Args:
            filepath: Output file path
        """
        heatmap = self.simulator.get_traffic_heatmap()

        data = []
        for (src, tgt), density in heatmap.items():
            road = self.simulator.network.get_road(src, tgt)

            if road:
                data.append({
                    'source': src,
                    'target': tgt,
                    'density': density,
                    'speed_limit': road.speed_limit,
                    'lanes': road.lanes,
                    'road_type': road.road_type.value,
                    'is_closed': road.is_closed,
                    'toll_cost': road.toll_cost
                })

        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)

        print(f"Traffic data exported to {filepath}")

    def generate_performance_metrics(self) -> Dict:
        """
        Generate performance evaluation metrics

        Returns:
            Dictionary of performance metrics
        """
        summary = self.simulator.get_summary()
        completed = self.simulator.completed_vehicles

        metrics = {
            'throughput': {
                'vehicles_per_hour': (
                    summary['vehicles']['completed'] /
                    (summary['simulation_time'] / 3600.0)
                    if summary['simulation_time'] > 0 else 0
                ),
                'completion_rate': (
                    summary['vehicles']['completed'] /
                    summary['vehicles']['spawned'] * 100
                    if summary['vehicles']['spawned'] > 0 else 0
                )
            },
            'efficiency': {
                'avg_fuel_per_km': (
                    summary['performance']['total_fuel_l'] /
                    summary['performance']['total_distance_km']
                    if summary['performance']['total_distance_km'] > 0 else 0
                ),
                'avg_speed_kmh': summary['performance']['avg_speed_kmh']
            },
            'reliability': {
                'avg_stops_per_trip': (
                    sum(v.stops_count for v in completed) / len(completed)
                    if completed else 0
                ),
                'avg_reroutes_per_trip': (
                    sum(v.route_deviations for v in completed) / len(completed)
                    if completed else 0
                )
            },
            'network_health': {
                'congestion_percentage': self._calculate_congestion_percentage(),
                'incident_rate': (
                    summary['traffic_management']['active_incidents'] /
                    summary['network']['num_roads'] * 100
                    if summary['network']['num_roads'] > 0 else 0
                )
            }
        }

        return metrics

    def _calculate_congestion_percentage(self) -> float:
        """Calculate percentage of congested roads"""
        heatmap = self.simulator.get_traffic_heatmap()
        densities = list(heatmap.values())

        if not densities:
            return 0.0

        congested = sum(1 for d in densities if d > 60)
        return (congested / len(densities)) * 100

    def generate_html_report(self, filepath: str = 'simulation_report.html'):
        """
        Generate HTML report with visualizations

        Args:
            filepath: Output file path
        """
        summary = self.simulator.get_summary()
        metrics = self.generate_performance_metrics()

        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>ITS Simulation Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            box-shadow: 0 0 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
            border-bottom: 2px solid #ddd;
            padding-bottom: 5px;
        }}
        .metric-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .metric-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .metric-card h3 {{
            margin: 0 0 10px 0;
            font-size: 14px;
            opacity: 0.9;
        }}
        .metric-card .value {{
            font-size: 32px;
            font-weight: bold;
            margin: 10px 0;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
        }}
        .timestamp {{
            color: #888;
            font-size: 14px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Intelligent Transportation System - Simulation Report</h1>
        <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

        <h2>Overview</h2>
        <div class="metric-grid">
            <div class="metric-card">
                <h3>Total Vehicles</h3>
                <div class="value">{summary['vehicles']['spawned']}</div>
            </div>
            <div class="metric-card">
                <h3>Completed Trips</h3>
                <div class="value">{summary['vehicles']['completed']}</div>
            </div>
            <div class="metric-card">
                <h3>Active Vehicles</h3>
                <div class="value">{summary['vehicles']['active']}</div>
            </div>
            <div class="metric-card">
                <h3>Simulation Time</h3>
                <div class="value">{summary['simulation_time']/60:.1f} min</div>
            </div>
        </div>

        <h2>Performance Metrics</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Average Speed</td>
                <td>{summary['performance']['avg_speed_kmh']:.2f} km/h</td>
            </tr>
            <tr>
                <td>Total Distance</td>
                <td>{summary['performance']['total_distance_km']:.2f} km</td>
            </tr>
            <tr>
                <td>Total Fuel Consumed</td>
                <td>{summary['performance']['total_fuel_l']:.2f} L</td>
            </tr>
            <tr>
                <td>Fuel Efficiency</td>
                <td>{metrics['efficiency']['avg_fuel_per_km']:.2f} L/km</td>
            </tr>
            <tr>
                <td>Average Trip Time</td>
                <td>{summary['performance']['avg_trip_time_min']:.2f} min</td>
            </tr>
        </table>

        <h2>Network Statistics</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Intersections</td>
                <td>{summary['network']['num_intersections']}</td>
            </tr>
            <tr>
                <td>Road Segments</td>
                <td>{summary['network']['num_roads']}</td>
            </tr>
            <tr>
                <td>Total Road Length</td>
                <td>{summary['network']['total_length_km']:.2f} km</td>
            </tr>
            <tr>
                <td>Congestion Rate</td>
                <td>{metrics['network_health']['congestion_percentage']:.1f}%</td>
            </tr>
        </table>

        <h2>Traffic Management</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Active Incidents</td>
                <td>{summary['traffic_management']['active_incidents']}</td>
            </tr>
            <tr>
                <td>Active Sensors</td>
                <td>{summary['traffic_management']['active_sensors']}</td>
            </tr>
            <tr>
                <td>Weather Condition</td>
                <td>{summary['traffic_management']['weather']['condition']}</td>
            </tr>
        </table>
    </div>
</body>
</html>
"""

        with open(filepath, 'w') as f:
            f.write(html)

        print(f"HTML report generated: {filepath}")

    def generate_full_report(self, output_dir: str = 'reports'):
        """
        Generate complete report suite

        Args:
            output_dir: Directory for output files
        """
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Generate all reports
        self.generate_summary_report(f'{output_dir}/summary.json')
        self.export_trip_data_csv(f'{output_dir}/trips.csv')
        self.export_traffic_data_csv(f'{output_dir}/traffic.csv')
        self.generate_html_report(f'{output_dir}/report.html')

        # Save metrics
        metrics = self.generate_performance_metrics()
        with open(f'{output_dir}/metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        print(f"\nFull report suite generated in '{output_dir}/' directory")
        print(f"  - summary.json: Overall simulation summary")
        print(f"  - trips.csv: Individual trip data")
        print(f"  - traffic.csv: Road-level traffic data")
        print(f"  - metrics.json: Performance metrics")
        print(f"  - report.html: Interactive HTML report")
