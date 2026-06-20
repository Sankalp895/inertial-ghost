import pandas as pd
import plotly.graph_objects as go
import numpy as np
import os
import sys

def plot_trajectory(csv_path):
    """
    Standard visualization for Inertial Ghost trajectories.
    Uses Red for GPS and Cyan for Ghost.
    """
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    
    fig = go.Figure()

    # GPS Path (Failed after 10s)
    fig.add_trace(go.Scatter3d(
        x=df['gps_x'], y=df['gps_y'], z=df['gps_z'],
        mode='lines',
        name='GPS Trajectory (Signal Loss)',
        line=dict(color='red', width=4)
    ))

    # Ghost Path (Continuous VIO)
    fig.add_trace(go.Scatter3d(
        x=df['ghost_x'], y=df['ghost_y'], z=df['ghost_z'],
        mode='lines',
        name='Inertial Ghost (VIO + EKF)',
        line=dict(color='cyan', width=5)
    ))

    # Marking the GPS Loss Event with a vertical "Failure Pole"
    loss_row = df[df['status'] == 'GPS_LOST']
    if not loss_row.empty:
        row = loss_row.iloc[0]
        # Vertical line from ground to failure point
        fig.add_trace(go.Scatter3d(
            x=[row['gps_x'], row['gps_x']],
            y=[row['gps_y'], row['gps_y']],
            z=[0, row['gps_z']],
            mode='lines',
            name='GPS FAILURE EVENT',
            line=dict(color='red', width=8)
        ))
        # Marker on top
        fig.add_trace(go.Scatter3d(
            x=[row['gps_x']], y=[row['gps_y']], z=[row['gps_z']],
            mode='markers+text',
            name='GPS DROPPED HERE',
            text=["💥 GPS LOST"],
            marker=dict(color='yellow', size=12, symbol='diamond'),
            textposition="top center"
        ))


    fig.update_layout(
        title="Inertial Ghost: 3D GPS-Denied Navigation",
        scene=dict(
            xaxis_title='X (m)',
            yaxis_title='Y (m)',
            zaxis_title='Z (m)',
            bgcolor="black"
        ),
        template="plotly_dark",
        margin=dict(r=0, l=0, b=0, t=50)
    )
    
    return fig

if __name__ == "__main__":
    path = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'demo_trajectory.csv')
    fig = plot_trajectory(path)
    if fig:
        fig.show()
