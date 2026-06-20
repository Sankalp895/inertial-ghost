"""
Vision Pipeline Demo - Phase 3 Deliverable
==========================================
Loops through EuRoC camera frames, detects and tracks ORB features using KLT,
computes the relative pose (R, t) between frames, and saves the output to a video file.
"""

from __future__ import annotations
import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# Setup project root on sys.path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.vision.camera_model import CameraModel
from src.vision.feature_tracker import FeatureTracker
from src.vision.geometry_engine import GeometryEngine

# Configuration
DATASET_DIR = ROOT / "data" / "datasets" / "euroc" / "MH_01_easy"
CAM_DIR = DATASET_DIR / "cam0"
OUTPUT_VIDEO = ROOT / "showcase" / "vision_output.mp4"
NUM_FRAMES = 500  # Number of frames to process for the demo

def main():
    if not CAM_DIR.exists():
        print(f"Dataset missing at {CAM_DIR}.")
        sys.exit(1)

    print("Initializing Vision Pipeline...")
    
    # Load camera model and YAML
    yaml_path = CAM_DIR / "sensor.yaml"
    if yaml_path.exists():
        cam_model = CameraModel.from_euroc_yaml(yaml_path)
    else:
        print("sensor.yaml not found, using default MH_01 K parameters.")
        cam_model = CameraModel()
        
    tracker = FeatureTracker(target_features=300)
    geometry = GeometryEngine(camera_matrix=cam_model.K)

    # Read data.csv
    csv_path = CAM_DIR / "data.csv"
    df = pd.read_csv(csv_path)
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # type: ignore
    fps = 20.0  # EuRoC cam runs at 20Hz
    res = cam_model.resolution
    
    # Needs to ensure showcase directory exists
    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    out_writer = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, fps, res)
    
    print(f"Processing {NUM_FRAMES} frames...")
    
    for idx, row in df.head(NUM_FRAMES).iterrows():
        img_name = row.iloc[1]
        img_path = CAM_DIR / "data" / img_name
        
        # Load and undistort image
        frame = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            continue
            
        frame_undistorted = cam_model.undistort_image(frame)
        color_frame = cv2.cvtColor(frame_undistorted, cv2.COLOR_GRAY2BGR)
        
        # Track features
        pts_prev, pts_curr, track_ids = tracker.track(frame_undistorted)
        
        # Calculate Relative Pose
        if len(pts_prev) >= 5:
            pose = geometry.compute_relative_pose(pts_prev, pts_curr)
            if pose is not None:
                # Print to console as required by blueprint
                print(f"Frame {idx:04d} | R: {pose.R.flatten()[:3]}... | t: {pose.t.flatten()} | Inliers: {pose.num_inliers}")
        
        # Visualization
        for pt_i, pt_j in zip(pts_prev, pts_curr):
            pt1 = (int(np.round(pt_i[0])), int(np.round(pt_i[1])))
            pt2 = (int(np.round(pt_j[0])), int(np.round(pt_j[1])))
            # Draw line indicating flow
            cv2.line(color_frame, pt1, pt2, (0, 255, 255), 1)
            # Draw dot for current position
            cv2.circle(color_frame, pt2, 2, (0, 0, 255), -1)
            
        # Draw frame counter
        cv2.putText(color_frame, f"Frame: {idx}", (20, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
        out_writer.write(color_frame)
        
    out_writer.release()
    print(f"Success! Vision Demo saved to {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()
