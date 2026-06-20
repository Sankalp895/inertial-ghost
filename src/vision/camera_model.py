"""
Camera model for EuRoC intrinsics and distortion.
"""
from __future__ import annotations
import numpy as np
import cv2
import yaml
from pathlib import Path

class CameraModel:
    """
    Handles camera intrinsics and distortion for monocular vision.
    Defaults to EuRoC MAV dataset cam0 (MH_01_easy).
    """

    def __init__(
        self,
        fx: float = 458.654,
        fy: float = 457.296,
        cx: float = 367.215,
        cy: float = 248.375,
        distortion_coeffs: np.ndarray | None = None,
        resolution: tuple[int, int] = (752, 480)
    ):
        """
        Initialize the camera model.
        """
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.resolution = resolution

        # Intrinsic matrix K
        self.K = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0]
        ], dtype=float)

        # Radial-tangential distortion [k1, k2, p1, p2]
        if distortion_coeffs is None:
            self.D = np.array([-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05], dtype=float)
        else:
            self.D = np.array(distortion_coeffs, dtype=float)

        # Precompute undistortion rectify maps for fast image processing
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.D, np.eye(3), self.K, self.resolution, cv2.CV_32FC1
        )

    @classmethod
    def from_euroc_yaml(cls, yaml_path: str | Path) -> CameraModel:
        """Loads camera parameters from a standard EuRoC sensor.yaml."""
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)

        intrinsics = data['intrinsics']
        resolution = data['resolution']
        dist_coeffs = data['distortion_coefficients']

        return cls(
            fx=intrinsics[0],
            fy=intrinsics[1],
            cx=intrinsics[2],
            cy=intrinsics[3],
            distortion_coeffs=dist_coeffs,
            resolution=tuple(resolution)
        )

    def undistort_image(self, frame: np.ndarray) -> np.ndarray:
        """
        Undistorts a raw image using precomputed maps.
        """
        if frame.shape[:2][::-1] != self.resolution:
            # Fallback if resolution doesn't match map
            return cv2.undistort(frame, self.K, self.D)
        return cv2.remap(frame, self.map1, self.map2, interpolation=cv2.INTER_LINEAR)

    def undistort_points(self, points: np.ndarray) -> np.ndarray:
        """
        Undistort an array of 2D points to normalized coordinates.
        Returns coordinates on the z=1 plane.
        """
        if len(points) == 0:
            return np.zeros((0, 2))

        pts_shaped = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        undistorted = cv2.undistortPoints(pts_shaped, self.K, self.D)
        return undistorted.reshape(-1, 2)
