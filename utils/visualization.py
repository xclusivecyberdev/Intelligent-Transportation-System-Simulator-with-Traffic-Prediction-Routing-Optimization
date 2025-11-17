"""
Visualization Utilities
Creates heatmaps, route visualizations, and traffic analytics
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
import seaborn as sns

try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


class TrafficVisualizer:
    """Visualize traffic simulation data"""

    def __init__(self, simulator):
        """
        Args:
            simulator: ITSSimulator instance
        """
        self.simulator = simulator
        self.network = simulator.network

    def plot_network(
        self,
        figsize: Tuple[int, int] = (12, 10),
        show_labels: bool = True,
        save_path: Optional[str] = None
    ):
        """
        Plot road network

        Args:
            figsize: Figure size
            show_labels: Show intersection labels
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=figsize)

        # Get positions
        pos = self.network.get_position_dict()

        # Draw roads
        for (src, tgt), roads in self.network.road_segments.items():
            for road in roads:
                src_pos = pos[src]
                tgt_pos = pos[tgt]

                # Color by road type
                color_map = {
                    'highway': 'red',
                    'arterial': 'orange',
                    'collector': 'yellow',
                    'local': 'gray',
                    'residential': 'lightgray'
                }

                color = color_map.get(road.road_type.value, 'gray')
                width = road.lanes * 0.5

                ax.plot([src_pos[0], tgt_pos[0]], [src_pos[1], tgt_pos[1]],
                       color=color, linewidth=width, alpha=0.6, zorder=1)

        # Draw intersections
        for inter_id, inter in self.network.intersections.items():
            color = 'red' if inter.has_traffic_light else 'blue'
            size = 100 if inter.has_traffic_light else 50

            ax.scatter(inter.x, inter.y, c=color, s=size, zorder=2, edgecolors='black')

            if show_labels:
                ax.text(inter.x, inter.y, str(inter_id), fontsize=8, ha='center')

        # Legend
        legend_elements = [
            mpatches.Patch(color='red', label='Highway'),
            mpatches.Patch(color='orange', label='Arterial'),
            mpatches.Patch(color='yellow', label='Collector'),
            mpatches.Patch(color='gray', label='Local'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
                      markersize=10, label='Traffic Light'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue',
                      markersize=8, label='Intersection')
        ]

        ax.legend(handles=legend_elements, loc='upper right')
        ax.set_title('Road Network', fontsize=16, fontweight='bold')
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def plot_traffic_heatmap(
        self,
        figsize: Tuple[int, int] = (12, 10),
        save_path: Optional[str] = None
    ):
        """
        Plot traffic density heatmap

        Args:
            figsize: Figure size
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=figsize)

        pos = self.network.get_position_dict()
        heatmap = self.simulator.get_traffic_heatmap()

        # Draw roads with color based on density
        for (src, tgt), density in heatmap.items():
            src_pos = pos[src]
            tgt_pos = pos[tgt]

            # Color by density
            if density < 20:
                color = 'green'
            elif density < 40:
                color = 'yellow'
            elif density < 60:
                color = 'orange'
            else:
                color = 'red'

            width = 2 + density / 20.0

            ax.plot([src_pos[0], tgt_pos[0]], [src_pos[1], tgt_pos[1]],
                   color=color, linewidth=width, alpha=0.7)

        # Draw intersections
        for inter_id, inter in self.network.intersections.items():
            ax.scatter(inter.x, inter.y, c='black', s=30, zorder=2)

        # Legend
        legend_elements = [
            mpatches.Patch(color='green', label='Free Flow (<20)'),
            mpatches.Patch(color='yellow', label='Light (20-40)'),
            mpatches.Patch(color='orange', label='Moderate (40-60)'),
            mpatches.Patch(color='red', label='Heavy (>60)')
        ]

        ax.legend(handles=legend_elements, loc='upper right')
        ax.set_title('Traffic Density Heatmap', fontsize=16, fontweight='bold')
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def plot_route(
        self,
        route: List[int],
        figsize: Tuple[int, int] = (12, 10),
        save_path: Optional[str] = None
    ):
        """
        Plot a specific route

        Args:
            route: List of intersection IDs
            figsize: Figure size
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=figsize)

        pos = self.network.get_position_dict()

        # Draw all roads in light gray
        for (src, tgt) in self.network.road_segments.keys():
            src_pos = pos[src]
            tgt_pos = pos[tgt]
            ax.plot([src_pos[0], tgt_pos[0]], [src_pos[1], tgt_pos[1]],
                   color='lightgray', linewidth=1, alpha=0.5)

        # Draw route in red
        for i in range(len(route) - 1):
            src = route[i]
            tgt = route[i + 1]

            src_pos = pos[src]
            tgt_pos = pos[tgt]

            ax.plot([src_pos[0], tgt_pos[0]], [src_pos[1], tgt_pos[1]],
                   color='red', linewidth=3, alpha=0.8, zorder=3)

            # Add arrow
            dx = tgt_pos[0] - src_pos[0]
            dy = tgt_pos[1] - src_pos[1]
            ax.arrow(src_pos[0], src_pos[1], dx*0.5, dy*0.5,
                    head_width=20, head_length=30, fc='red', ec='red',
                    alpha=0.6, zorder=3)

        # Draw intersections
        for inter_id in self.network.intersections.keys():
            inter = self.network.intersections[inter_id]

            if inter_id in route:
                if inter_id == route[0]:
                    color, size = 'green', 200  # Start
                elif inter_id == route[-1]:
                    color, size = 'blue', 200  # End
                else:
                    color, size = 'red', 100  # Waypoint
            else:
                color, size = 'lightgray', 30

            ax.scatter(inter.x, inter.y, c=color, s=size, zorder=4, edgecolors='black')

        ax.set_title('Route Visualization', fontsize=16, fontweight='bold')
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def plot_vehicle_animation(
        self,
        duration: int = 60,
        interval: int = 100,
        save_path: Optional[str] = None
    ):
        """
        Animated visualization of vehicle movement

        Args:
            duration: Animation duration in steps
            interval: Milliseconds between frames
            save_path: Path to save animation
        """
        fig, ax = plt.subplots(figsize=(12, 10))

        pos = self.network.get_position_dict()

        # Draw roads
        for (src, tgt) in self.network.road_segments.keys():
            src_pos = pos[src]
            tgt_pos = pos[tgt]
            ax.plot([src_pos[0], tgt_pos[0]], [src_pos[1], tgt_pos[1]],
                   color='gray', linewidth=1, alpha=0.5)

        # Vehicle scatter plot
        vehicle_scatter = ax.scatter([], [], c='red', s=50, zorder=5)

        def update(frame):
            self.simulator.step()

            positions = self.simulator.get_vehicle_positions()

            if positions:
                x = [p['position'][0] for p in positions]
                y = [p['position'][1] for p in positions]
                vehicle_scatter.set_offsets(np.c_[x, y])

            ax.set_title(f'Traffic Simulation - Step {self.simulator.step_count}',
                        fontsize=16, fontweight='bold')

            return vehicle_scatter,

        anim = FuncAnimation(fig, update, frames=duration, interval=interval, blit=True)

        if save_path:
            anim.save(save_path, writer='pillow', fps=10)

        plt.show()

    def plot_statistics(
        self,
        figsize: Tuple[int, int] = (14, 8),
        save_path: Optional[str] = None
    ):
        """
        Plot simulation statistics

        Args:
            figsize: Figure size
            save_path: Path to save figure
        """
        summary = self.simulator.get_summary()

        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # Vehicle statistics
        ax1 = axes[0, 0]
        vehicle_data = summary['vehicles']
        categories = ['Spawned', 'Active', 'Completed']
        values = [vehicle_data['spawned'], vehicle_data['active'], vehicle_data['completed']]

        ax1.bar(categories, values, color=['blue', 'orange', 'green'])
        ax1.set_title('Vehicle Statistics', fontweight='bold')
        ax1.set_ylabel('Count')

        # Performance metrics
        ax2 = axes[0, 1]
        perf_data = summary['performance']
        metrics = ['Distance\n(km)', 'Fuel\n(L)', 'Avg Speed\n(km/h)', 'Avg Time\n(min)']
        perf_values = [
            perf_data['total_distance_km'],
            perf_data['total_fuel_l'],
            perf_data['avg_speed_kmh'],
            perf_data['avg_trip_time_min']
        ]

        ax2.bar(metrics, perf_values, color=['purple', 'brown', 'cyan', 'magenta'])
        ax2.set_title('Performance Metrics', fontweight='bold')
        ax2.set_ylabel('Value')

        # Traffic management
        ax3 = axes[1, 0]
        traffic_mgmt = summary['traffic_management']
        mgmt_labels = ['Incidents', 'Sensors']
        mgmt_values = [
            traffic_mgmt['active_incidents'],
            traffic_mgmt['active_sensors']
        ]

        ax3.bar(mgmt_labels, mgmt_values, color=['red', 'blue'])
        ax3.set_title('Traffic Management', fontweight='bold')
        ax3.set_ylabel('Count')

        # Network stats
        ax4 = axes[1, 1]
        network_stats = summary['network']
        ax4.text(0.1, 0.8, f"Intersections: {network_stats['num_intersections']}", fontsize=12)
        ax4.text(0.1, 0.6, f"Roads: {network_stats['num_roads']}", fontsize=12)
        ax4.text(0.1, 0.4, f"Total Length: {network_stats['total_length_km']:.1f} km", fontsize=12)
        ax4.text(0.1, 0.2, f"Avg Degree: {network_stats['avg_degree']:.2f}", fontsize=12)
        ax4.set_title('Network Statistics', fontweight='bold')
        ax4.axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()

    def create_interactive_map(self, save_path: str = 'traffic_map.html'):
        """
        Create interactive HTML map using Plotly

        Args:
            save_path: Path to save HTML file
        """
        if not PLOTLY_AVAILABLE:
            print("Plotly not available. Install with: pip install plotly")
            return

        # Create figure
        fig = go.Figure()

        pos = self.network.get_position_dict()
        heatmap = self.simulator.get_traffic_heatmap()

        # Add roads
        for (src, tgt), density in heatmap.items():
            src_pos = pos[src]
            tgt_pos = pos[tgt]

            # Color by density
            if density < 20:
                color = 'green'
            elif density < 40:
                color = 'yellow'
            elif density < 60:
                color = 'orange'
            else:
                color = 'red'

            fig.add_trace(go.Scatter(
                x=[src_pos[0], tgt_pos[0]],
                y=[src_pos[1], tgt_pos[1]],
                mode='lines',
                line=dict(color=color, width=2 + density/20),
                hovertext=f"Density: {density:.1f}",
                showlegend=False
            ))

        # Add intersections
        x_coords = [inter.x for inter in self.network.intersections.values()]
        y_coords = [inter.y for inter in self.network.intersections.values()]

        fig.add_trace(go.Scatter(
            x=x_coords,
            y=y_coords,
            mode='markers',
            marker=dict(size=8, color='black'),
            name='Intersections'
        ))

        # Add vehicles
        vehicle_positions = self.simulator.get_vehicle_positions()
        if vehicle_positions:
            veh_x = [v['position'][0] for v in vehicle_positions]
            veh_y = [v['position'][1] for v in vehicle_positions]

            fig.add_trace(go.Scatter(
                x=veh_x,
                y=veh_y,
                mode='markers',
                marker=dict(size=10, color='blue', symbol='diamond'),
                name='Vehicles'
            ))

        fig.update_layout(
            title='Interactive Traffic Map',
            xaxis_title='X (meters)',
            yaxis_title='Y (meters)',
            hovermode='closest',
            width=1200,
            height=800
        )

        fig.write_html(save_path)
        print(f"Interactive map saved to {save_path}")
