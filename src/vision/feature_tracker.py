"""
KLT Pyramid Optical Flow feature tracking with forward-backward quality filter.
"""
from __future__ import annotations
import numpy as np
import cv2

from .feature_detector import FeatureDetector


class TrackManager:
    """Manages unique IDs and ages for tracked features."""

    def __init__(self):
        self.next_id = 0
        self.track_ids: list[int] = []
        self.age: list[int] = []

    def init_tracks(self, num_new: int):
        new_ids = list(range(self.next_id, self.next_id + num_new))
        self.track_ids.extend(new_ids)
        self.age.extend([0] * num_new)
        self.next_id += num_new

    def filter_tracks(self, mask: np.ndarray):
        if len(mask) != len(self.track_ids):
            raise ValueError("Mask size must match number of tracks.")

        self.track_ids = [tid for i, tid in enumerate(self.track_ids) if mask[i]]
        self.age = [a for i, a in enumerate(self.age) if mask[i]]

    def increment_age(self):
        self.age = [a + 1 for a in self.age]


class FeatureTracker:
    """
    Tracks features across successive frames using KLT optical flow.
    Applies forward-backward consistency check to reject poor tracks.
    """

    def __init__(self, target_features: int = 500, min_distance: int = 20):
        self.target_features = target_features
        self.min_distance = min_distance

        self.detector = FeatureDetector(target_features=target_features)
        self.track_manager = TrackManager()

        self.prev_image: np.ndarray | None = None
        self.prev_points: np.ndarray = np.zeros((0, 2), dtype=np.float32)

        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )

    def _create_detection_mask(self, image_shape, existing_points: np.ndarray) -> np.ndarray:
        """Create a mask to avoid detecting close to existing points."""
        mask = np.ones(image_shape[:2], dtype=np.uint8) * 255
        for pt in existing_points:
            x, y = int(np.round(pt[0])), int(np.round(pt[1]))
            # draw a disabled circle around existing point
            # catch out-of-bounds gracefully
            cv2.circle(mask, (x, y), self.min_distance, 0, -1)
        return mask

    def track(self, curr_image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Tracks features from the previous frame to the current frame.
        Replenishes features if count drops below target.

        Returns:
            matched_prev: (N, 2) coords in previous frame
            matched_curr: (N, 2) coords in current frame
            track_ids:    (N,) unique ID per tracked feature
        """
        curr_gray = curr_image
        if len(curr_image.shape) == 3:
            curr_gray = cv2.cvtColor(curr_image, cv2.COLOR_BGR2GRAY)

        # 1. Initialization
        if self.prev_image is None or len(self.prev_points) == 0:
            new_pts = self.detector.detect(curr_gray)
            if len(new_pts) > 0:
                self.prev_points = new_pts
                self.track_manager.init_tracks(len(new_pts))
            self.prev_image = curr_gray
            return np.zeros((0, 2)), np.zeros((0, 2)), np.array([])

        # 2. Forward KLT
        curr_points, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_image, curr_gray, self.prev_points, None, **self.lk_params
        )
        st_fwd = st_fwd.reshape(-1)

        # 3. Backward KLT (Quality Filter)
        good_mask = (st_fwd == 1)
        curr_points_good = curr_points[good_mask]
        prev_points_good = self.prev_points[good_mask]

        if len(curr_points_good) > 0:
            prev_points_back, st_bck, _ = cv2.calcOpticalFlowPyrLK(
                curr_gray, self.prev_image, curr_points_good, None, **self.lk_params
            )
            st_bck = st_bck.reshape(-1)

            # Check displacement magnitude
            fb_err = np.linalg.norm(prev_points_good - prev_points_back, axis=1)
            # Threshold = 1.0 px
            fb_mask = (st_bck == 1) & (fb_err <= 1.0)

            # Reconstruct final mask over ALL original prev_points
            final_mask = np.zeros(len(self.prev_points), dtype=bool)
            good_indices = np.where(good_mask)[0]
            final_mask[good_indices[fb_mask]] = True
        else:
            final_mask = np.zeros(len(self.prev_points), dtype=bool)

        # 4. Harvest successful matches
        tracked_prev = self.prev_points[final_mask]
        tracked_curr = curr_points[final_mask]

        self.track_manager.filter_tracks(final_mask)
        self.track_manager.increment_age()

        out_prev = tracked_prev.copy()
        out_curr = tracked_curr.copy()
        out_ids = np.array(self.track_manager.track_ids)

        # 5. Replenish features if needed
        self.prev_points = tracked_curr
        if len(self.prev_points) < self.target_features:
            mask = self._create_detection_mask(curr_gray.shape, self.prev_points)
            new_pts = self.detector.detect(curr_gray, mask=mask)
            if len(new_pts) > 0:
                num_needed = self.target_features - len(self.prev_points)
                new_pts = new_pts[:num_needed]
                self.prev_points = np.vstack([self.prev_points, new_pts])
                self.track_manager.init_tracks(len(new_pts))

        self.prev_image = curr_gray
        return out_prev, out_curr, out_ids
