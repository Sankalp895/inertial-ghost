"""
15-dimensional state vector for IMU dead-reckoning and later EKF fusion.

Layout (15D total, quaternion stored separately as a Quaternion object):
    p   = [px, py, pz]           — position  (m)
    v   = [vx, vy, vz]           — velocity  (m/s)
    q   = [qw, qx, qy, qz]      — attitude  (unit quaternion)
    b_a = [bax, bay, baz]        — accel bias (m/s²)
    b_g = [bgx, bgy, bgz]        — gyro bias  (rad/s)
"""

from __future__ import annotations
import numpy as np
import copy
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.math.quaternion import Quaternion


class StateVector:
    """
    Manages the 15D navigation state used throughout the dead-reckoning
    pipeline and the future ESKF.
    """

    def __init__(
        self,
        position: np.ndarray | None = None,
        velocity: np.ndarray | None = None,
        attitude: Quaternion | None = None,
        bias_acc: np.ndarray | None = None,
        bias_gyro: np.ndarray | None = None,
    ):
        """
        Initialise state with optional values (defaults to zeros / identity).
        """
        self.position: np.ndarray = (
            np.array(position, dtype=float) if position is not None
            else np.zeros(3)
        )
        self.velocity: np.ndarray = (
            np.array(velocity, dtype=float) if velocity is not None
            else np.zeros(3)
        )
        self.attitude: Quaternion = (
            attitude if attitude is not None
            else Quaternion.identity()
        )
        self.bias_acc: np.ndarray = (
            np.array(bias_acc, dtype=float) if bias_acc is not None
            else np.zeros(3)
        )
        self.bias_gyro: np.ndarray = (
            np.array(bias_gyro, dtype=float) if bias_gyro is not None
            else np.zeros(3)
        )

    # ---- property accessors ------------------------------------------------

    @property
    def p(self) -> np.ndarray:
        return self.position

    @property
    def v(self) -> np.ndarray:
        return self.velocity

    @property
    def q(self) -> Quaternion:
        return self.attitude

    @property
    def b_a(self) -> np.ndarray:
        return self.bias_acc

    @property
    def b_g(self) -> np.ndarray:
        return self.bias_gyro

    # ---- mutation helpers ---------------------------------------------------

    def update(
        self,
        position: np.ndarray | None = None,
        velocity: np.ndarray | None = None,
        attitude: Quaternion | None = None,
        bias_acc: np.ndarray | None = None,
        bias_gyro: np.ndarray | None = None,
    ):
        """In-place update of any state component."""
        if position is not None:
            self.position = np.array(position, dtype=float)
        if velocity is not None:
            self.velocity = np.array(velocity, dtype=float)
        if attitude is not None:
            self.attitude = attitude
        if bias_acc is not None:
            self.bias_acc = np.array(bias_acc, dtype=float)
        if bias_gyro is not None:
            self.bias_gyro = np.array(bias_gyro, dtype=float)

    def copy(self) -> StateVector:
        """Return an independent deep copy of this state."""
        return StateVector(
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            attitude=Quaternion.from_array(self.attitude.q.copy()),
            bias_acc=self.bias_acc.copy(),
            bias_gyro=self.bias_gyro.copy(),
        )

    def to_flat(self) -> np.ndarray:
        """
        Serialise to a flat 16-element array
        [px,py,pz, vx,vy,vz, qw,qx,qy,qz, bax,bay,baz, bgx,bgy,bgz].
        (16 elements because the quaternion occupies 4 slots.)
        """
        return np.concatenate([
            self.position,
            self.velocity,
            self.attitude.q,
            self.bias_acc,
            self.bias_gyro,
        ])

    @classmethod
    def from_flat(cls, arr: np.ndarray) -> StateVector:
        """
        Reconstruct a StateVector from a flat 16-element array.
        """
        if len(arr) != 16:
            raise ValueError("Flat array must have exactly 16 elements.")
        
        sv = cls(
            position=arr[0:3].copy(),
            velocity=arr[3:6].copy(),
            attitude=Quaternion.from_array(arr[6:10].copy()),
            bias_acc=arr[10:13].copy(),
            bias_gyro=arr[13:16].copy(),
        )
        return sv

    def to_tum_row(self, timestamp: float) -> str:
        """
        Returns a TUM-compatible trajectory formatted string:
        timestamp tx ty tz qx qy qz qw
        """
        # NOTE: TUM specification expects quaternion in (qx, qy, qz, qw)
        # Our internal representation is (qw, qx, qy, qz)
        p = self.position
        q = self.attitude
        return f"{timestamp:.6f} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {q.x:.6f} {q.y:.6f} {q.z:.6f} {q.w:.6f}"

    def __repr__(self) -> str:
        return (
            f"StateVector(\n"
            f"  p   = {self.position},\n"
            f"  v   = {self.velocity},\n"
            f"  q   = {self.attitude},\n"
            f"  b_a = {self.bias_acc},\n"
            f"  b_g = {self.bias_gyro}\n"
            f")"
        )
