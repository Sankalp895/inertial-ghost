from __future__ import annotations
import numpy as np

class Quaternion:
    """
    A class to represent and manipulate quaternions for SO(3) rotations.
    Based on Joan Sola's 'Quaternion Kinematics for the Error-State Kalman Filter'.
    
    Convention used:
    State vector: [qw, qx, qy, qz] where qw is the real part (scalar),
    and (qx, qy, qz) is the vector part.
    This uses the Hamiltonian convention (right-handed).
    """

    def __init__(self, qw: float, qx: float, qy: float, qz: float):
        """
        Initializes the quaternion [qw, qx, qy, qz].
        """
        self.q = np.array([qw, qx, qy, qz], dtype=float)
        self.normalize()

    @classmethod
    def from_array(cls, q_array: np.ndarray):
        """Creates a Quaternion from a 4-element array [qw, qx, qy, qz]."""
        return cls(q_array[0], q_array[1], q_array[2], q_array[3])

    @classmethod
    def identity(cls):
        """Returns the identity quaternion [1, 0, 0, 0]."""
        return cls(1.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_rotation_matrix(cls, R: np.ndarray) -> Quaternion:
        """
        Converts a 3x3 rotation matrix to a unit quaternion.
        Uses the robust version (Shepperd's algorithm snippet).
        """
        tr = np.trace(R)
        if tr > 0:
            S = np.sqrt(tr + 1.0) * 2
            qw = 0.25 * S
            qx = (R[2, 1] - R[1, 2]) / S
            qy = (R[0, 2] - R[2, 0]) / S
            qz = (R[1, 0] - R[0, 1]) / S
        elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            qw = (R[2, 1] - R[1, 2]) / S
            qx = 0.25 * S
            qy = (R[0, 1] + R[1, 0]) / S
            qz = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            qw = (R[0, 2] - R[2, 0]) / S
            qx = (R[0, 1] + R[1, 0]) / S
            qy = 0.25 * S
            qz = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            qw = (R[1, 0] - R[0, 1]) / S
            qx = (R[0, 2] + R[2, 0]) / S
            qy = (R[1, 2] + R[2, 1]) / S
            qz = 0.25 * S
        return cls(qw, qx, qy, qz)

    def normalize(self):
        """Normalizes the quaternion to ensure it represents a valid SO(3) rotation."""
        norm = np.linalg.norm(self.q)
        if norm < 1e-10:
            raise ValueError("Cannot normalize a zero quaternion.")
        self.q /= norm

    @property
    def w(self): return self.q[0]

    @property
    def x(self): return self.q[1]

    @property
    def y(self): return self.q[2]

    @property
    def z(self): return self.q[3]

    @property
    def vec(self):
        """Returns the imaginary (vector) part of the quaternion [qx, qy, qz]."""
        return self.q[1:4]

    def conjugate(self):
        """Returns the conjugate of the quaternion: [qw, -qx, -qy, -qz]."""
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def inverse(self):
        """
        Returns the inverse of the quaternion.
        For unit quaternions, the inverse is equal to the conjugate.
        """
        # Since we always normalize, conjugate is mathematically identical to inverse.
        return self.conjugate()

    def __mul__(self, other):
        """
        Quaternion multiplication (Hamilton product).
        q = q1 * q2 represents the rotation q1 followed by q2 (or vice versa locally,
        Sola uses standard Hamilton conventions).

        For q = pt, where p = [pw, px, py, pz] and t = [tw, tx, ty, tz]:
        qw = pw*tw - px*tx - py*ty - pz*tz
        qx = pw*tx + px*tw + py*tz - pz*ty
        qy = pw*ty - px*tz + py*tw + pz*tx
        qz = pw*tz + px*ty - py*tx + pz*tw
        """
        if not isinstance(other, Quaternion):
            raise TypeError("Multiplication only supported with another Quaternion.")

        pw, px, py, pz = self.w, self.x, self.y, self.z
        tw, tx, ty, tz = other.w, other.x, other.y, other.z

        qw = pw*tw - px*tx - py*ty - pz*tz
        qx = pw*tx + px*tw + py*tz - pz*ty
        qy = pw*ty - px*tz + py*tw + pz*tx
        qz = pw*tz + px*ty - py*tx + pz*tw

        return Quaternion(qw, qx, qy, qz)

    def rotate(self, v: np.ndarray) -> np.ndarray:
        """
        Rotates a 3D vector v using this quaternion.
        v_rotated = q * v_quat * q*
        where v_quat = [0, vx, vy, vz] and q* is the conjugate.
        """
        if len(v) != 3:
            raise ValueError("Vector must be 3-dimensional.")
        
        v_quat = Quaternion(0.0, v[0], v[1], v[2])
        # v' = q * v * q^(-1)
        rotated_quat = self * v_quat * self.conjugate()
        
        return rotated_quat.vec

    @classmethod
    def exp_map(cls, theta: np.ndarray) -> Quaternion:
        """
        Exponential map mapping a 3D rotation vector (axis-angle) into SO(3) as a Quaternion.
        δq = [cos(|θ|/2), sin(|θ|/2) * θ/|θ|]
        """
        angle = np.linalg.norm(theta)
        if angle < 1e-12:
            return cls(1.0, 0.0, 0.0, 0.0)
        axis = theta / angle
        half_angle = angle / 2.0
        s = np.sin(half_angle)
        return cls(np.cos(half_angle), axis[0]*s, axis[1]*s, axis[2]*s)

    def log_map(self) -> np.ndarray:
        """
        Logarithm map mapping the quaternion back to a 3D rotation vector (axis-angle) in so(3).
        """
        norm_v = np.linalg.norm(self.vec)
        if norm_v < 1e-12:
            return np.zeros(3)
        angle = 2.0 * np.arctan2(norm_v, self.w)
        return (angle / norm_v) * self.vec

    def to_rotation_matrix(self) -> np.ndarray:
        """
        Converts the quaternion to a 3x3 rotation matrix.
        Useful for visualization or cross-checking, though internal state tracking
        should rely on the quaternion itself.
        """
        qw, qx, qy, qz = self.w, self.x, self.y, self.z
        
        R = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz),     2*(qx*qz + qw*qy)],
            [2*(qx*qy + qw*qz),     1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
            [2*(qx*qz - qw*qy),     2*(qy*qz + qw*qx),     1 - 2*(qx**2 + qy**2)]
        ])
        return R

    def __repr__(self):
        return f"Quaternion(qw={self.w:.5f}, qx={self.x:.5f}, qy={self.y:.5f}, qz={self.z:.5f})"
