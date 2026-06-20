"""
Factor Graph Optimization (FGO) backend using SciPy non-linear least squares.
Provides an alternative or smoothing backend to the ESKF.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares

from .state_vector import StateVector
from ..math.quaternion import Quaternion


class PriorFactor:
    """Constrains a state to a known prior value (e.g., origin)."""
    def __init__(self, state_idx: int, prior_state: StateVector, weight: float = 1e4):
        self.state_idx = state_idx
        self.prior_state = prior_state
        self.weight = weight

    def residual(self, state: StateVector) -> np.ndarray:
        # Error in pos, vel, bias_acc, bias_gyro
        dp = state.p - self.prior_state.p
        dv = state.v - self.prior_state.v
        dba = state.b_a - self.prior_state.b_a
        dbg = state.b_g - self.prior_state.b_g
        # Error in attitude
        dq = state.q * self.prior_state.q.conjugate()
        dtheta = dq.log_map()  # 3D error vector

        return np.concatenate([dp, dv, dtheta, dba, dbg]) * self.weight


class IMUFactor:
    """Constrains consecutive states using IMU pre-integration."""
    def __init__(self, idx_i: int, idx_j: int, dt: float, dp_im: np.ndarray, 
                 dv_im: np.ndarray, dq_im: Quaternion, cov_inv: np.ndarray):
        self.idx_i = idx_i
        self.idx_j = idx_j
        self.dt = dt
        self.dp_im = dp_im
        self.dv_im = dv_im
        self.dq_im = dq_im
        self.weight_matrix = np.linalg.cholesky(cov_inv) # For Mahalanobis distance
        self.gravity = np.array([0.0, 0.0, 9.81])

    def residual(self, state_i: StateVector, state_j: StateVector) -> np.ndarray:
        # Expected motion based on pre-integration
        p_err = state_j.p - state_i.p - state_i.v * self.dt - 0.5 * self.gravity * self.dt**2 - self.dp_im
        v_err = state_j.v - state_i.v - self.gravity * self.dt - self.dv_im
        
        # Attitude error
        q_err = state_j.q * (state_i.q * self.dq_im).conjugate()
        theta_err = q_err.log_map()

        # Bias random walk error (should be near 0)
        ba_err = state_j.b_a - state_i.b_a
        bg_err = state_j.b_g - state_i.b_g

        raw_residual = np.concatenate([p_err, v_err, theta_err, ba_err, bg_err])
        return self.weight_matrix @ raw_residual


class VisionFactor:
    """Constrains relative pose between two frames based on optical flow."""
    def __init__(self, idx_i: int, idx_j: int, R_meas: np.ndarray, t_meas: np.ndarray, weight: float = 100.0):
        self.idx_i = idx_i
        self.idx_j = idx_j
        self.R_meas = R_meas
        self.t_meas = t_meas
        self.weight = weight

    def residual(self, state_i: StateVector, state_j: StateVector) -> np.ndarray:
        # Predicted relative translation
        t_pred = state_j.p - state_i.p
        # Normalize because vision (monocular) translation is up to scale
        if np.linalg.norm(t_pred) > 1e-6:
            t_pred = t_pred / np.linalg.norm(t_pred)
            
        t_err = t_pred - self.t_meas.reshape(3)

        # Predicted relative rotation
        q_rel_pred = state_j.q * state_i.q.conjugate()
        q_meas = Quaternion.from_rotation_matrix(self.R_meas)
        
        q_err = q_meas * q_rel_pred.conjugate()
        theta_err = q_err.log_map()

        return np.concatenate([t_err, theta_err]) * self.weight


class FactorGraph:
    """
    Manages states and computes combined residuals for least squares optimization.
    """
    def __init__(self):
        self.states: list[StateVector] = []
        self.prior_factors: list[PriorFactor] = []
        self.imu_factors: list[IMUFactor] = []
        self.vision_factors: list[VisionFactor] = []

    def add_state(self, state: StateVector) -> int:
        self.states.append(state.copy())
        return len(self.states) - 1

    def _pack_states(self) -> np.ndarray:
        """Serializes current states into a flat array for optimizer."""
        # Each state has 15 elements: p(3), v(3), att(4), ba(3), bg(3) = 16 nominal
        # But we optimize over error states (15 DOF). For simplicity, we pack nominal here,
        # but in a true local-parameterization we use error states. 
        # Here we use a slightly simpler form: pack full parameters.
        array = []
        for s in self.states:
            array.extend(s.p)
            array.extend(s.v)
            array.extend(s.q.q)
            array.extend(s.b_a)
            array.extend(s.b_g)
        return np.array(array, dtype=float)

    def _unpack_states(self, values: np.ndarray):
        """Deserializes array back into state objects."""
        s_len = 16 # Nominal representation length
        for i in range(len(self.states)):
            idx = i * s_len
            self.states[i].p = values[idx:idx+3]
            self.states[i].v = values[idx+3:idx+6]
            
            q_vals = values[idx+6:idx+10]
            # Re-normalize attitude
            norm = np.linalg.norm(q_vals)
            if norm > 1e-8:
                q_vals /= norm
            self.states[i].q = Quaternion(*q_vals)
            
            self.states[i].b_a = values[idx+10:idx+13]
            self.states[i].b_g = values[idx+13:idx+16]

    def _compute_residuals(self, values: np.ndarray) -> np.ndarray:
        """Evaluates all factors and returns flat residual vector."""
        self._unpack_states(values)
        residuals = []

        for factor in self.prior_factors:
            residuals.append(factor.residual(self.states[factor.state_idx]))
            
        for factor in self.imu_factors:
            s_i = self.states[factor.idx_i]
            s_j = self.states[factor.idx_j]
            residuals.append(factor.residual(s_i, s_j))

        for factor in self.vision_factors:
            s_i = self.states[factor.idx_i]
            s_j = self.states[factor.idx_j]
            residuals.append(factor.residual(s_i, s_j))

        if not residuals:
            return np.array([])
            
        return np.concatenate(residuals)

    def optimize(self):
        """Runs SciPy non-linear least squares on the graph."""
        if not self.states:
            return
            
        x0 = self._pack_states()
        
        # Levenberg-Marquardt optimization
        res = least_squares(
            self._compute_residuals, 
            x0, 
            method='lm', 
            ftol=1e-4, 
            xtol=1e-4,
            max_nfev=50
        )
        
        self._unpack_states(res.x)

