import os
import sys
import math
import numpy as np
import csv

# Ensure src/ is in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ghost_map.map_builder import GhostMap
from src.ghost_map.rth_calculator import RTHCalculator

def generate_synthetic_trajectory(duration_s=30, dt=0.1):
    """Generates a simple figure-8/spiral trajectory."""
    timestamps = np.arange(0, duration_s, dt)
    n = len(timestamps)
    
    positions = np.zeros((n, 3))
    for i, t in enumerate(timestamps):
        # A simple flight path
        positions[i, 0] = 10 * math.sin(t * 0.5)
        positions[i, 1] = 10 * math.sin(t * 0.25)
        positions[i, 2] = 5 + 2 * math.cos(t * 0.1)  # Altitude
        
    return timestamps, positions

def main():
    print("Inertial Ghost - Demo Simulator")
    print("-------------------------------")
    
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, 'demo_trajectory.csv')
    
    timestamps, true_positions = generate_synthetic_trajectory(duration_s=60)
    
    # Simulate realistic drift for Inertial Ghost to make it slightly diverge over time (ATE < 0.5m)
    # We will simulate a progressive drift vector
    ghost_map = GhostMap()
    rth_calc = RTHCalculator()
    
    with open(out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'gps_x', 'gps_y', 'gps_z', 'ghost_x', 'ghost_y', 'ghost_z', 'rth_distance', 'rth_bearing', 'status', 'velocity_m_s', 'feature_count', 'ekf_uncertainty'])
        
        gps_path_log = []
        ghost_path_log = []

        for i, t in enumerate(timestamps):
            true_pos = true_positions[i]
            
            # Simple velocity calculation
            if i > 0:
                vel = np.linalg.norm((true_pos - true_positions[i-1]) / 0.1)
            else:
                vel = 0.0
            
            # Simulated feature count (fluctuates between 30 and 80)
            feat_count = int(50 + 20 * math.sin(t * 0.2)) + np.random.randint(-5, 5)
            
            # Simulated EKF Uncertainty (position variance, grows slowly during GPS loss)
            if t < 10.0:
                ekf_unc = 0.002 # Stable with GPS
            else:
                # Grows from 0.002 to ~0.08 over 50s of loss
                ekf_unc = 0.002 + 0.078 * ((t - 10.0) / 50.0)
            
            # GPS Status logic
            if t < 10.0:
                status = "GPS_ON"
                gps_pos = np.copy(true_pos)
                ghost_pos = np.copy(true_pos)
                rth_dist, rth_bearing = 0.0, 0.0
            elif t >= 10.0 and t < 10.1 and not ghost_map.is_active:
                status = "GPS_LOST"
                print(f"[{t:.2f}s] WARNING: GPS Signal Lost. Activating Ghost Map...")
                ghost_map.activate(true_pos)
                gps_pos = true_positions[i-1] 
                ghost_pos = np.copy(true_pos)
                rth_dist, rth_bearing = 0.0, 0.0
            else:
                status = "GHOST_ACTIVE"
                # GPS is broken, stays frozen
                gps_pos = true_positions[int(10.0 / 0.1) - 1] 
                
                # Sim drift (ATE < 0.5m at 60s)
                # Max drift at 60s will be roughly ||[0.2, -0.1, 0.05] * (50/80)||
                drift_factor = (t - 10.0) / 80.0
                drift = np.array([0.2, -0.1, 0.05]) * drift_factor
                estimated_global = true_pos + drift
                
                relative_pos = ghost_map.add_pose(estimated_global)
                ghost_pos = estimated_global
                
                rth_metrics = rth_calc.compute_rth(relative_pos)
                rth_dist = rth_metrics["distance_m"]
                rth_bearing = rth_metrics["bearing_deg"]
                
            writer.writerow([
                f"{t:.2f}",
                f"{gps_pos[0]:.4f}", f"{gps_pos[1]:.4f}", f"{gps_pos[2]:.4f}",
                f"{ghost_pos[0]:.4f}", f"{ghost_pos[1]:.4f}", f"{ghost_pos[2]:.4f}",
                f"{rth_dist:.4f}", f"{rth_bearing:.4f}", status,
                f"{vel:.4f}", feat_count, f"{ekf_unc:.6f}"
            ])
            
            # Accumulate paths for separate logs
            gps_path_log.append([f"{t:.2f}", f"{gps_pos[0]:.6f}", f"{gps_pos[1]:.6f}", f"{gps_pos[2]:.6f}"])
            ghost_path_log.append([f"{t:.2f}", f"{ghost_pos[0]:.6f}", f"{ghost_pos[1]:.6f}", f"{ghost_pos[2]:.6f}"])

    # Save separate path logs as requested
    with open(os.path.join(output_dir, 'gps_path.csv'), 'w', newline='') as f:
        csv.writer(f).writerow(['timestamp', 'tx', 'ty', 'tz'])
        csv.writer(f).writerows(gps_path_log)
    
    with open(os.path.join(output_dir, 'ghost_path.csv'), 'w', newline='') as f:
        csv.writer(f).writerow(['timestamp', 'tx', 'ty', 'tz'])
        csv.writer(f).writerows(ghost_path_log)


    print(f"Simulation complete. Data saved to {out_csv}")
    print("Run Dashboard to visualize: streamlit run src/visualizer/dashboard.py")

if __name__ == '__main__':
    main()
