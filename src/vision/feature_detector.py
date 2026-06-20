"""
ORB-based feature detector with grid-based spatial distribution.
"""
import numpy as np
import cv2

# AMD Radeon Optimization (Software-only constraint allows leveraging local OpenCL)
cv2.ocl.setUseOpenCL(True)


class FeatureDetector:
    """
    Detects ORB keypoints.
    Configured to ensure robust detection and spatial distribution.
    """

    def __init__(self, target_features: int = 500, grid_size: tuple[int, int] = (4, 4)):
        """
        Args:
            target_features: Desired number of features per frame.
            grid_size: Optional (rows, cols) for bucketing features (not fully utilized here
                       as we use mask-based spacing, but conceptually useful).
        """
        self.target_features = target_features
        self.grid_size = grid_size

        self.orb = cv2.ORB_create(
            nfeatures=target_features,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=31,
            fastThreshold=20
        )

    def detect(self, image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """
        Extracts keypoints using ORB.

        Args:
            image: Grayscale image (undistorted).
            mask: Optional binary mask (255=detect, 0=ignore) to prevent detecting
                  close to existing tracks.

        Returns:
            (N, 2) array of [x, y] coordinates.
        """
        keypoints = self.orb.detect(image, mask=mask)

        if not keypoints:
            return np.zeros((0, 2), dtype=np.float32)

        # Extract (x,y) from cv2.KeyPoint objects
        pts = np.array([kp.pt for kp in keypoints], dtype=np.float32)
        return pts
