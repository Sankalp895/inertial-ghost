import pandas as pd
from pathlib import Path

# Paths
GT_CSV = Path("data/datasets/euroc/MH_01_easy/state_groundtruth_estimate0/data.csv")
GT_TUM = Path("data/datasets/euroc/MH_01_easy/ground_truth.tum")

if not GT_CSV.exists():
    print(f"Ground Truth CSV not found at {GT_CSV}")
    exit(1)

# Read EuRoC format
# timestamp [ns], p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z [], ...
df = pd.read_csv(GT_CSV)

# Extract relevant columns
# EuRoC: [timestamp, px, py, pz, qw, qx, qy, qz, ...]
# TUM:   [timestamp(s), tx, ty, tz, qx, qy, qz, qw]
ts_sec = df.iloc[:, 0].values / 1e9
px = df.iloc[:, 1].values
py = df.iloc[:, 2].values
pz = df.iloc[:, 3].values
qw = df.iloc[:, 4].values
qx = df.iloc[:, 5].values
qy = df.iloc[:, 6].values
qz = df.iloc[:, 7].values

# Write TUM
with open(GT_TUM, 'w') as f:
    for i in range(len(ts_sec)):
        f.write(f"{ts_sec[i]:.6f} {px[i]:.6f} {py[i]:.6f} {pz[i]:.6f} {qx[i]:.6f} {qy[i]:.6f} {qz[i]:.6f} {qw[i]:.6f}\n")

print(f"Successfully converted Ground Truth to TUM format: {GT_TUM}")
