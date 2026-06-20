import numpy as np

class GhostMap:
    """
    Maintains an origin-locked relative coordinate system when GPS is lost.
    
    This class handles the transformation logic between the global fixed 
    frame (takeoff/GPS origin) and the local visual-inertial frame 
    established at the moment of GPS signal loss.
    """
    def __init__(self):
        self.is_active = False
        self.origin_pos = np.zeros(3)
        self.origin_rot = np.eye(3)
        self.path = []
        
    def activate(self, current_pos: np.ndarray, current_rot: np.ndarray = np.eye(3)):
        """
        Activates the Ghost Map, locking the current position as the relative origin.
        
        Args:
            current_pos: The (x,y,z) coordinate in global frame at activation moment.
            current_rot: The 3x3 rotation matrix in global frame at activation moment.
        """
        self.is_active = True
        self.origin_pos = np.copy(current_pos)
        self.origin_rot = np.copy(current_rot)
        self.path = []
        # The first point in the Ghost frame is always (0,0,0)
        self.add_pose(current_pos)

    def deactivate(self):
        """Disables the ghost mapping system."""
        self.is_active = False

    def add_pose(self, global_pos: np.ndarray) -> np.ndarray:
        """
        Converts a global position to the relative frame of the locked origin
        and appends it to the internal path buffer.
        
        Returns:
            The relative position vector [x, y, z] in the local frame.
        """
        if not self.is_active:
            raise RuntimeError("GhostMap is not active. Call activate() first.")
            
        # We transform the global vector to the relative frame:
        # P_local = R_origin^T * (P_global - P_origin)
        diff = global_pos - self.origin_pos
        relative_pos = self.origin_rot.T @ diff
        
        self.path.append(relative_pos)
        return relative_pos
    
    def get_path(self) -> np.ndarray:
        """
        Retrieves the recorded local trajectory.
        
        Returns:
            An N x 3 numpy array of local coordinates.
        """
        return np.array(self.path)

    def get_current_drift(self, true_global: np.ndarray, estimated_global: np.ndarray) -> float:
        """Calculates Euclidean error between truth and ghost estimate."""
        return float(np.linalg.norm(true_global - estimated_global))
