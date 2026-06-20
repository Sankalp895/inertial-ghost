"""
IMU pre-integration module for dead-reckoning state propagation.

Given bias-corrected accelerometer and gyroscope measurements, this module
propagates position, velocity, and attitude through a simple first-order
Euler integration scheme at 200 Hz.

Gravity compensation is applied in the world frame after rotating the
body-frame acceleration.
"""

from __future__ import annotations
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.math.quaternion import Quaternion
from src.fusion.state_vector import StateVector


# Standard gravity vector in the world frame (NED or ENU — here we use
# ENU where Z points up, matching EuRoC ground-truth convention).
GRAVITY_WORLD = np.array([0.0, 0.0, 9.81])


class IMUPreIntegrator:
    """
    Propagates a StateVector through raw IMU measurements using
    bias-corrected first-order Euler integration.

    Pipeline per sample:
        1.  ω = gyro_raw − b_g           → corrected angular velocity
        2.  δq = small-angle quaternion from ω·dt
        3.  q  = q ⊗ δq                  → updated attitude
        4.  a_body = acc_raw − b_a        → bias-corrected body accel
        5.  a_world = R(q) · a_body       → rotate into world frame
        6.  a_world -= g                  → gravity compensation
        7.  v += a_world · dt             → velocity update
        8.  p += v · dt                   → position update
    """

    def __init__(self, gravity: np.ndarray | None = None):
        """
        Args:
            gravity: World-frame gravity vector (default [0, 0, 9.81]).
        """
        self.gravity = gravity if gravity is not None else GRAVITY_WORLD.copy()

    @staticmethod
    def _small_angle_quaternion(omega: np.ndarray, dt: float) -> Quaternion:
        """
        Build a quaternion representing a small rotation ω·dt.

        For small angles θ = |ω|·dt :
            q ≈ [cos(θ/2), sin(θ/2)·ω̂]
        When θ → 0 we use the Taylor expansion to avoid division by zero.
        """
        angle = np.linalg.norm(omega) * dt
        if angle < 1e-12:
            # First-order Taylor: cos(θ/2)≈1, sin(θ/2)≈θ/2
            return Quaternion(1.0, *(omega * dt / 2.0))
        axis = omega / np.linalg.norm(omega)
        half = angle / 2.0
        return Quaternion(np.cos(half), *(np.sin(half) * axis))

    def integrate(
        self,
        state: StateVector,
        timestamps: np.ndarray,
        acc_raw: np.ndarray,
        gyro_raw: np.ndarray,
        b_a: np.ndarray,
        b_g: np.ndarray,
    ) -> tuple[np.ndarray, StateVector]:
        """
        Run dead-reckoning integration over the supplied IMU segment.

        Args:
            state:      Initial StateVector (will NOT be mutated).
            timestamps: (N,) array — may be in nanoseconds.
            acc_raw:    (N, 3) raw accelerometer readings.
            gyro_raw:   (N, 3) raw gyroscope readings.
            b_a:        (3,) accelerometer bias to subtract.
            b_g:        (3,) gyroscope bias to subtract.

        Returns:
            trajectory: (N, 3) array of world-frame positions.
            final_state: StateVector after the last sample.
        """
        N = len(timestamps)
        trajectory = np.zeros((N, 3))

        # Work on a copy so caller's state is untouched
        s = state.copy()
        s.update(bias_acc=b_a, bias_gyro=b_g)

        # Convert timestamps to seconds if they look like nanoseconds
        ts = timestamps.astype(float)
        if ts[-1] - ts[0] > 1e6:
            ts = ts / 1e9

        trajectory[0] = s.position.copy()

        for i in range(1, N):
            dt = ts[i] - ts[i - 1]
            if dt <= 0:
                trajectory[i] = s.position.copy()
                continue

            # --- Gyroscope: attitude update ----------------------------------
            omega = gyro_raw[i] - s.b_g
            dq = self._small_angle_quaternion(omega, dt)
            s.attitude = s.attitude * dq
            s.attitude.normalize()

            # --- Accelerometer: velocity & position update -------------------
            a_body = acc_raw[i] - s.b_a
            a_world = s.attitude.rotate(a_body)
            a_world = a_world - self.gravity   # gravity compensation

            s.velocity = s.velocity + a_world * dt
            s.position = s.position + s.velocity * dt

            trajectory[i] = s.position.copy()

        return trajectory, s
