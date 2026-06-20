"""
Error-State Kalman Filter (ESKF) implementation.
"""
from __future__ import annotations
import numpy as np
import scipy.linalg

from .state_vector import StateVector
from ..math.quaternion import Quaternion


class ESKF:
    """
    15-state Error-State Kalman Filter for IMU-Vision fusion.
    State: [p(3), v(3), attitude_error(3), b_a(3), b_g(3)]
    """
    def __init__(self, initial_state: StateVector):
        self.nominal_state = initial_state.copy()
        
        # 15x15 Covariance Matrix (P)
        self.P = np.eye(15) * 1e-4

        # Noise parameters (Increase for faster initialization)
        self.sigma_accel = 0.05
        self.sigma_gyro = 0.01
        self.sigma_ba = 1.0e-2
        self.sigma_bg = 1.0e-2

        self.gravity = np.array([0.0, 0.0, 9.81])

    def predict(self, a_m: np.ndarray, w_m: np.ndarray, dt: float):
        """
        IMU prediction step. Propagates nominal state and error covariance P.
        """
        a_b = a_m - self.nominal_state.b_a
        w_b = w_m - self.nominal_state.b_g

        # 1. Nominal State Kinematics
        R = self.nominal_state.q.to_rotation_matrix()
        a_w = R @ a_b - self.gravity

        # p = p + v*dt + 0.5*a*dt^2
        new_p = self.nominal_state.p + self.nominal_state.v * dt + 0.5 * a_w * dt**2
        # v = v + a*dt
        new_v = self.nominal_state.v + a_w * dt
        # q = q * exp(w*dt)
        dq = Quaternion.exp_map(w_b * dt)
        new_q = self.nominal_state.q * dq
        new_q.normalize()

        self.nominal_state.update(position=new_p, velocity=new_v, attitude=new_q)

        # 2. Error-State Covariance Fx
        Fx = np.zeros((15, 15))
        Fx[0:3, 3:6] = np.eye(3)
        Fx[3:6, 6:9] = -R @ self._skew(a_b)
        Fx[3:6, 9:12] = -R
        Fx[6:9, 6:9] = -self._skew(w_b)
        Fx[6:9, 12:15] = -np.eye(3)

        F = np.eye(15) + Fx * dt

        # 3. Process Noise Q
        Fi = np.zeros((15, 12))
        Fi[3:6, 0:3] = -R
        Fi[6:9, 3:6] = -np.eye(3)
        Fi[9:12, 6:9] = np.eye(3)
        Fi[12:15, 9:12] = np.eye(3)

        Q_c = np.zeros((12, 12))
        Q_c[0:3, 0:3] = np.eye(3) * self.sigma_accel**2
        Q_c[3:6, 3:6] = np.eye(3) * self.sigma_gyro**2
        Q_c[6:9, 6:9] = np.eye(3) * self.sigma_ba**2
        Q_c[9:12, 9:12] = np.eye(3) * self.sigma_bg**2

        Q_d = Fi @ Q_c @ Fi.T * dt

        # 4. Covariance Update
        self.P = F @ self.P @ F.T + Q_d

    def update_pose(self, p_meas: np.ndarray, q_meas: Quaternion, 
                    R_p: np.ndarray, R_q: np.ndarray):
        """
        Loosely-coupled absolute pose update (Visual Odometry integration).
        """
        # Translation Innovation
        innov_p = p_meas - self.nominal_state.p
        H_p = np.zeros((3, 15))
        H_p[0:3, 0:3] = np.eye(3)

        # Rotation Innovation
        # q_meas = q_nom * exp(theta_err) => exp(theta_err) = q_nom^-1 * q_meas
        q_err = self.nominal_state.q.conjugate() * q_meas
        innov_q = q_err.log_map()
        H_q = np.zeros((3, 15))
        H_q[0:3, 6:9] = np.eye(3)

        # Stack measurements
        innov = np.concatenate([innov_p, innov_q])
        H = np.vstack([H_p, H_q])
        R_cov = scipy.linalg.block_diag(R_p, R_q)

        self._apply_update(innov, H, R_cov)

    def _apply_update(self, innov: np.ndarray, H: np.ndarray, R_cov: np.ndarray):
        """Applies Kalman gain and state injection."""
        S = H @ self.P @ H.T + R_cov
        K = self.P @ H.T @ np.linalg.inv(S)

        # 1. Compute error state
        delta_x = K @ innov

        # 2. Inject error state into nominal state
        dp = delta_x[0:3]
        dv = delta_x[3:6]
        dtheta = delta_x[6:9]
        dba = delta_x[9:12]
        dbg = delta_x[12:15]

        new_p = self.nominal_state.p + dp
        new_v = self.nominal_state.v + dv
        
        # Correct attitude (Body-frame error injection)
        dq = Quaternion.exp_map(dtheta)
        new_q = self.nominal_state.q * dq
        new_q.normalize()

        new_ba = self.nominal_state.b_a + dba
        new_bg = self.nominal_state.b_g + dbg

        self.nominal_state.update(
            position=new_p, velocity=new_v, attitude=new_q,
            bias_acc=new_ba, bias_gyro=new_bg
        )

        # 3. ESKF Covariance Reset
        # P = (I - KH) P (I - KH)' + K R_cov K' (Joseph form for stability)
        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_cov @ K.T

    def _skew(self, v: np.ndarray) -> np.ndarray:
        """Constructs a skew-symmetric matrix from a 3D vector."""
        return np.array([
            [   0,  -v[2],  v[1]],
            [ v[2],    0, -v[0]],
            [-v[1],  v[0],    0]
        ])
