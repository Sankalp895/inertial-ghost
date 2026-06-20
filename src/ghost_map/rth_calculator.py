import math
import numpy as np

class RTHCalculator:
    """
    Computes Return-to-Home (RTH) parameters relative to the local Ghost Map origin.
    
    This calculator yields metrics (bearing and distance) that allow the flight 
    system to steer back to its origin in the absence of a global GPS reference.
    """
    def __init__(self):
        pass

    def compute_rth(self, current_relative_pos: np.ndarray) -> dict:
        """
        Computes the RTH vector pointing from current relative position to the 
        local Ghost frame origin (0, 0, 0).
        
        Args:
            current_relative_pos: The [x, y, z] coordinate relative to the loss origin.
        
        Returns:
            Dictionary with distance (metres) and bearing (degrees, 0-360).
        """
        # Vector points from current_pos (P) to origin (O=0): V = O - P = -P
        dx, dy, dz = -current_relative_pos
        
        distance = float(np.linalg.norm(current_relative_pos))
        
        # Calculate horizontal bearing in the relative plane
        # Standard math atan2 uses (y, x)
        bearing_rad = math.atan2(dy, dx)
        bearing_deg = math.degrees(bearing_rad)
        
        # Normalise to [0, 360) for clear reporting in dashboard metrics
        bearing_deg = (bearing_deg + 360) % 360
        
        return {
            "distance_m": distance,
            "bearing_deg": bearing_deg,
            # X/Y/Z Components for directional guidance
            "vector": np.array([dx, dy, dz])
        }

    @staticmethod
    def get_arrival_status(current_dist: float, threshold: float = 1.0) -> bool:
        """Determines if the vehicle is within acceptable deviation of its origin."""
        return current_dist < threshold
