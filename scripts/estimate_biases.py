import sys
import numpy as np
from pathlib import Path

# Setup project root on sys.path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.imu.imu_reader import IMUDataReader
from src.imu.bias_estimator import BiasEstimator

def main():
    IMU_CSV = ROOT / "data" / "datasets" / "euroc" / "MH_01_easy" / "imu0" / "data.csv"
    reader = IMUDataReader(IMU_CSV)
    imu_data = reader.load_data()
    
    estimator = BiasEstimator()
    b_a, b_g = estimator.estimate(imu_data)
    
    print(f"Observed Acceleration (b_a): {b_a}")
    print(f"Observed Gyro (b_g): {b_g}")
    print(f"Norm of b_a: {np.linalg.norm(b_a)}")

if __name__ == "__main__":
    main()
