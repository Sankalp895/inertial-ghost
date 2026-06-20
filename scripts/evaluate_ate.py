"""
ATE Evaluator - Phase 4 Deliverable
===================================
Evaluates Absolute Trajectory Error (ATE) using the 'evo' package
against the EuRoC ground truth.
"""

import sys
import argparse
import subprocess
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Evaluate Absolute Trajectory Error (ATE) using evo")
    parser.add_argument('--gt', type=str, required=True, help="Path to ground truth data.csv")
    parser.add_argument('--est', type=str, required=True, help="Path to estimated trajectory csv")
    parser.add_argument('--max_drift', type=float, default=0.5, help="Target max drift (meters)")
    args = parser.parse_args()

    print(f"Loading Ground Truth: {args.gt}")
    print(f"Loading Estimate: {args.est}")
    print("Handing over to evo_ape for rigorous SE(3) alignment...")
    print("-" * 50)

    # evo package executable 'evo_ape'
    cmd = [
        "evo_ape", "tum", 
        args.gt, args.est, 
        "-a", # align to ground truth (Umeyama/SE3)
        "--t_max_diff", "0.05",
        "-v"
    ]
    
    try:
        # Run evo command and stream output
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
        
        # Simple extraction of RMSE from the output table
        # We look for a line containing "rmse"
        rmse = None
        for line in result.stdout.split('\n'):
            if "rmse" in line and not "max" in line:
                try:
                    rmse = float(line.split()[1])
                except Exception:
                    pass
                
        if rmse is not None:
            print("-" * 50)
            if rmse < args.max_drift:
                print(f"✅ SUCCESS: Drift is {rmse:.4f}m, remaining under the {args.max_drift}m threshold!")
            else:
                print(f"❌ FAILURE: Drift of {rmse:.4f}m exceeds the {args.max_drift}m threshold.")
        else:
            print("⚠️ Could not parse RMSE from evo output.")

    except subprocess.CalledProcessError as e:
        print(f"evo_ape failed with error:\n{e.stderr}")
        sys.exit(1)
    except FileNotFoundError:
        print("❌ 'evo_ape' not found. Please ensure the 'evo' package is installed via pip (pip install evo).")
        sys.exit(1)

if __name__ == "__main__":
    main()
