"""
Dead-Reckoning Demo — Phase 2 Validation Script
=================================================
Runs a 30-second IMU-only trajectory on the EuRoC MH_01_easy dataset,
plots the 3D path against ground truth, and reports the drift rate.

Usage:
    python scripts/dead_reckoning_demo.py
"""

from __future__ import annotations
import sys
from pathlib import Path

# Project root on sys.path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3-D projection)

from src.imu.imu_reader import IMUDataReader
from src.imu.bias_estimator import BiasEstimator
from src.imu.pre_integrator import IMUPreIntegrator
from src.fusion.state_vector import StateVector
from src.math.quaternion import Quaternion


# ── Configuration ───────────────────────────────────────────────────────────
DATASET_PATH   = ROOT / "data" / "datasets" / "euroc" / "MH_01_easy.h5"
SAMPLE_RATE    = 200.0          # Hz
CALIB_SECONDS  = 10.0           # stationary window for bias estimation
RUN_SECONDS    = 30.0           # integration window
RUN_SAMPLES    = int(SAMPLE_RATE * RUN_SECONDS)
CALIB_SAMPLES  = int(SAMPLE_RATE * CALIB_SECONDS)


def load_ground_truth(gt_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Attempt to load a ground-truth trajectory from CSV or HDF5.
    Returns (timestamps, positions N×3) or None.
    """
    if not gt_path.exists():
        return None
    try:
        import h5py
        with h5py.File(gt_path, 'r') as f:
            if 'gt_timestamps' in f and 'gt_positions' in f:
                return np.array(f['gt_timestamps']), np.array(f['gt_positions'])
    except Exception:
        pass
    try:
        data = np.loadtxt(gt_path, delimiter=',', skiprows=1)
        return data[:, 0], data[:, 1:4]
    except Exception:
        return None


def compute_drift(trajectory: np.ndarray,
                  gt_positions: np.ndarray | None,
                  duration_s: float) -> float | None:
    """
    Euclidean distance between final estimated and ground-truth position,
    divided by elapsed time → m/s drift rate.
    """
    if gt_positions is None or len(gt_positions) == 0:
        return None
    # Use the last position from both
    est = trajectory[-1]
    gt  = gt_positions[min(len(gt_positions) - 1, len(trajectory) - 1)]
    return float(np.linalg.norm(est - gt) / duration_s)


def main():
    # ── 1.  Load IMU data ───────────────────────────────────────────────────
    if not DATASET_PATH.exists():
        print(f"❌  Dataset not found: {DATASET_PATH}")
        print("   Please download the EuRoC MH_01_easy dataset and convert")
        print("   it to HDF5 with keys 'timestamps', 'acc', 'gyro'.")
        print("\n   ⮕ Generating synthetic demo data instead …\n")
        imu_data = _generate_synthetic_data()
        gt_result = _generate_synthetic_gt(imu_data)
    else:
        reader = IMUDataReader(DATASET_PATH)
        imu_data = reader.load_data()
        gt_result = load_ground_truth(
            DATASET_PATH.parent / "MH_01_easy_gt.csv"
        )

    total_samples = len(imu_data['timestamps'])
    needed = CALIB_SAMPLES + RUN_SAMPLES
    if total_samples < needed:
        print(f"⚠️  Only {total_samples} samples available; "
              f"need {needed}. Using all available data.")

    # ── 2.  Bias estimation (first 10 s, stationary) ────────────────────────
    estimator = BiasEstimator(sample_rate_hz=SAMPLE_RATE,
                              calibration_seconds=CALIB_SECONDS)
    b_a, b_g = estimator.estimate(imu_data)
    print(estimator.summary())

    # ── 3.  Dead-reckoning integration (next 30 s) ──────────────────────────
    start_idx = CALIB_SAMPLES
    end_idx   = min(start_idx + RUN_SAMPLES, total_samples)

    ts_seg   = imu_data['timestamps'][start_idx:end_idx]
    acc_seg  = imu_data['acc'][start_idx:end_idx]
    gyro_seg = imu_data['gyro'][start_idx:end_idx]

    initial_state = StateVector()  # origin, zero velocity, identity attitude
    integrator    = IMUPreIntegrator()
    trajectory, final_state = integrator.integrate(
        state=initial_state,
        timestamps=ts_seg,
        acc_raw=acc_seg,
        gyro_raw=gyro_seg,
        b_a=b_a,
        b_g=b_g,
    )
    actual_duration = (end_idx - start_idx) / SAMPLE_RATE
    print(f"\n✅  Integrated {end_idx - start_idx} samples "
          f"({actual_duration:.1f} s)")
    print(f"Final position : {final_state.position}")
    print(f"Final velocity : {final_state.velocity}")

    # ── 4.  Drift analysis ──────────────────────────────────────────────────
    gt_positions = None
    if gt_result is not None:
        _, gt_positions = gt_result

    drift_rate = compute_drift(trajectory, gt_positions, actual_duration)
    if drift_rate is not None:
        print(f"\n📏  Drift rate : {drift_rate:.4f} m/s "
              f"({drift_rate * actual_duration:.2f} m over "
              f"{actual_duration:.0f} s)")
    else:
        total_disp = np.linalg.norm(trajectory[-1] - trajectory[0])
        print(f"\n📏  Total displacement (no GT): {total_disp:.2f} m "
              f"over {actual_duration:.0f} s")

    # ── 5.  3-D trajectory plot ─────────────────────────────────────────────
    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection='3d')
    ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2],
            label='IMU Dead-Reckoning', linewidth=1.2)

    if gt_positions is not None and len(gt_positions) > 0:
        n_gt = min(len(gt_positions), len(trajectory))
        ax.plot(gt_positions[:n_gt, 0],
                gt_positions[:n_gt, 1],
                gt_positions[:n_gt, 2],
                label='Ground Truth', linewidth=1.2, linestyle='--')

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('IMU-Only Dead-Reckoning vs Ground Truth')
    ax.legend()
    plt.tight_layout()
    plt.show()


# ── Synthetic fallback (when no real dataset is available) ──────────────────

def _generate_synthetic_data() -> dict:
    """Produce synthetic IMU data: 40 s of stationary + slight rotation."""
    N = int(SAMPLE_RATE * (CALIB_SECONDS + RUN_SECONDS))
    ts = np.arange(N) / SAMPLE_RATE * 1e9   # nanoseconds
    acc  = np.zeros((N, 3))
    gyro = np.zeros((N, 3))

    # Stationary: acc measures gravity in body Z
    acc[:, 2] = 9.81
    # Add small realistic noise
    rng = np.random.default_rng(42)
    acc  += rng.normal(0, 0.05, acc.shape)
    gyro += rng.normal(0, 0.002, gyro.shape)

    return {'timestamps': ts, 'acc': acc, 'gyro': gyro}


def _generate_synthetic_gt(imu_data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Ground truth for synthetic data: stationary at origin."""
    N = len(imu_data['timestamps'])
    ts  = imu_data['timestamps']
    pos = np.zeros((N, 3))
    return ts, pos


if __name__ == "__main__":
    main()
