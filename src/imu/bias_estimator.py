"""
Static calibration module for estimating IMU sensor biases.

Uses the first N seconds of stationary data to compute mean accelerometer
and gyroscope offsets (b_a, b_g) that are subtracted during pre-integration.
"""

import numpy as np


class BiasEstimator:
    """
    Estimates accelerometer and gyroscope biases from a stationary segment
    of IMU data.

    The EuRoC MH_01_easy dataset begins with the agent stationary on a table.
    By averaging the first `calibration_seconds` of data we obtain a stable
    estimate of the sensor DC offsets.

    Note: The raw accelerometer reading while stationary includes gravity.
    We store the *full* mean (including gravity) as b_a so that the
    pre-integrator can subtract it and then add back the known gravity
    vector in the world frame.  This avoids hard-coding the gravity
    axis in the body frame which can vary with sensor mounting.
    """

    def __init__(self, sample_rate_hz: float = 200.0,
                 calibration_seconds: float = 10.0):
        """
        Args:
            sample_rate_hz: IMU sampling frequency (Hz).
            calibration_seconds: Duration of stationary window to average.
        """
        self.sample_rate_hz = sample_rate_hz
        self.calibration_seconds = calibration_seconds
        self.num_calibration_samples = int(sample_rate_hz * calibration_seconds)

        # Results (populated after estimate())
        self.b_a: np.ndarray | None = None  # (3,)
        self.b_g: np.ndarray | None = None  # (3,)

    def estimate(self, imu_data: dict) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute biases from the first `calibration_seconds` of data.

        Args:
            imu_data: dict with keys 'acc' (N,3) and 'gyro' (N,3).

        Returns:
            (b_a, b_g) — each a (3,) numpy array.

        Raises:
            ValueError: if there are fewer samples than required.
        """
        acc = imu_data['acc']
        gyro = imu_data['gyro']

        n = self.num_calibration_samples
        if len(acc) < n or len(gyro) < n:
            raise ValueError(
                f"Need at least {n} samples for calibration, "
                f"got acc={len(acc)}, gyro={len(gyro)}."
            )

        # Mean of stationary segment
        self.b_a = np.mean(acc[:n], axis=0)    # includes gravity component
        self.b_g = np.mean(gyro[:n], axis=0)   # ideally near zero

        return self.b_a, self.b_g

    def summary(self) -> str:
        """Human-readable summary of the estimated biases."""
        if self.b_a is None or self.b_g is None:
            return "Biases not yet estimated. Call estimate() first."

        lines = [
            "=== IMU Bias Estimation ===",
            f"Calibration window : {self.calibration_seconds} s "
            f"({self.num_calibration_samples} samples @ {self.sample_rate_hz} Hz)",
            f"Accel bias  (b_a)  : [{self.b_a[0]:+.6f}, {self.b_a[1]:+.6f}, {self.b_a[2]:+.6f}] m/s²",
            f"Gyro  bias  (b_g)  : [{self.b_g[0]:+.6f}, {self.b_g[1]:+.6f}, {self.b_g[2]:+.6f}] rad/s",
        ]
        return "\n".join(lines)
