"""
Geometry logic for computing the Essential Matrix and relative visual pose.
"""
from __future__ import annotations
import numpy as np
import cv2
from dataclasses import dataclass


@dataclass
class RelativePose:
    """Represents a relative transformation T_curr_prev."""
    R: np.ndarray         # (3x3)
    t: np.ndarray         # (3x1) Unit translation vector
    inlier_ratio: float
    num_inliers: int


class GeometryEngine:
    """
    Calculates essential matrix and recovers R and t from feature matches.
    """

    def __init__(self, camera_matrix: np.ndarray):
        """
        Args:
            camera_matrix: K (intrinsic matrix)
        """
        self.K = camera_matrix

    def compute_relative_pose(self, pts1: np.ndarray, pts2: np.ndarray) -> RelativePose | None:
        """
        Computes the relative pose (R, t) mapping from frame 1 to frame 2.

        Args:
            pts1: (N, 2) coords in previous frame
            pts2: (N, 2) coords in current frame

        Returns:
            RelativePose or None if matrix discovery fails/degenerates.
        """
        if len(pts1) < 5:
            return None

        # RANSAC threshold = 1.0 px
        E, mask = cv2.findEssentialMat(
            pts1, pts2, self.K, method=cv2.RANSAC, prob=0.999, threshold=1.0
        )

        if E is None or mask is None:
            return None

        num_inliers = int(np.sum(mask))
        inlier_ratio = num_inliers / len(pts1)

        if inlier_ratio < 0.5 or num_inliers < 10:
            return None

        # Recover pose T_21 (rotation and translation from frame 1 to frame 2)
        _, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, self.K, mask=mask)

        if R is None or t is None:
            return None

        return RelativePose(
            R=R,
            t=t,
            inlier_ratio=inlier_ratio,
            num_inliers=num_inliers
        )
