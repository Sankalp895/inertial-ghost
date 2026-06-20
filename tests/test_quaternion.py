import unittest
import numpy as np
import sys
from pathlib import Path

# Add root to path so we can import src.math.quaternion instead of math.quaternion
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.math.quaternion import Quaternion

class TestQuaternion(unittest.TestCase):

    def setUp(self):
        # Identity
        self.q_id = Quaternion.identity()
        # Some arbitrary normalized quaternion
        self.q_rand = Quaternion(1.0, 2.0, 3.0, 4.0)

    def test_initialization_and_normalization(self):
        q = Quaternion(1.0, 1.0, 1.0, 1.0)
        np.testing.assert_allclose(q.q, np.array([0.5, 0.5, 0.5, 0.5]))
        np.testing.assert_allclose(np.linalg.norm(q.q), 1.0)

    def test_identity(self):
        np.testing.assert_allclose(self.q_id.q, np.array([1.0, 0.0, 0.0, 0.0]))

    def test_conjugate(self):
        q_conj = self.q_rand.conjugate()
        expected_conj = np.array([self.q_rand.w, -self.q_rand.x, -self.q_rand.y, -self.q_rand.z])
        np.testing.assert_allclose(q_conj.q, expected_conj)

    def test_multiplication_identity(self):
        # q * I = q
        res1 = self.q_rand * self.q_id
        np.testing.assert_allclose(res1.q, self.q_rand.q)
        
        # I * q = q
        res2 = self.q_id * self.q_rand
        np.testing.assert_allclose(res2.q, self.q_rand.q)

    def test_multiplication_inverse(self):
        # q * q^-1 = I
        res = self.q_rand * self.q_rand.inverse()
        # Due to floating point it might not be perfect 1.0 and 0.0s, so using allclose
        np.testing.assert_allclose(res.q, self.q_id.q, atol=1e-10)

    def test_vector_rotation(self):
        # Rotate a vector [1, 0, 0] by 90 degrees around Z axis.
        # Quaternion for 90 degree around Z: [cos(45), 0, 0, sin(45)]
        angle = np.pi / 2.0
        qz = Quaternion(np.cos(angle/2), 0.0, 0.0, np.sin(angle/2))
        
        v = np.array([1.0, 0.0, 0.0])
        v_rot = qz.rotate(v)
        
        # Expected rot: [0, 1, 0]
        expected_v = np.array([0.0, 1.0, 0.0])
        np.testing.assert_allclose(v_rot, expected_v, atol=1e-10)

        # Rotate by 180 around Y axis
        # [cos(90), 0, sin(90), 0] = [0, 0, 1, 0]
        qy = Quaternion(0.0, 0.0, 1.0, 0.0)
        v2 = np.array([1.0, 0.0, 0.0])
        v2_rot = qy.rotate(v2)
        # Expected: [-1, 0, 0]
        expected_v2 = np.array([-1.0, 0.0, 0.0])
        np.testing.assert_allclose(v2_rot, expected_v2, atol=1e-10)

if __name__ == "__main__":
    unittest.main()
