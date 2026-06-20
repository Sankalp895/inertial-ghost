import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

class IMUDataReader:
    """
    Reads IMU data (accelerometer and gyroscope) from a raw EuRoC data.csv dataset.
    This class expects the standard EuRoC format with columns for timestamps, gyro, and acc.
    """

    def __init__(self, filepath: str | Path):
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.filepath}")

    def load_data(self) -> dict:
        """
        Loads the accelerometer and gyroscope data from the EuRoC CSV file.
        
        Returns:
            dict containing:
                'timestamps': np.ndarray (N,) containing time in nanoseconds
                'acc': np.ndarray (N, 3) containing linear acceleration (m/s^2)
                'gyro': np.ndarray (N, 3) containing angular velocity (rad/s)
        """
        df = pd.read_csv(self.filepath)
        # EuRoC format: timestamp [ns], w_RS_S_x, w_RS_S_y, w_RS_S_z, a_RS_S_x, a_RS_S_y, a_RS_S_z
        imu_data = {}
        imu_data['timestamps'] = df.iloc[:, 0].values
        # Gyro columns: 1, 2, 3
        imu_data['gyro'] = df.iloc[:, 1:4].values
        # Accel columns: 4, 5, 6
        imu_data['acc'] = df.iloc[:, 4:7].values
                
        return imu_data

    @staticmethod
    def plot_raw_streams(imu_data: dict, num_samples: int = 1000):
        """
        Visualizes the raw accelerometer and gyroscope streams to analyze noise and bias.
        Visualizes the first `num_samples` (default 1000 samples = 5 seconds at 200Hz).
        """
        timestamps = imu_data['timestamps'][:num_samples]
        acc = imu_data['acc'][:num_samples]
        gyro = imu_data['gyro'][:num_samples]

        # Shift timestamps to start at 0 for easier plotting
        t_sec = timestamps - timestamps[0]
        # if t_sec is in nanoseconds, convert to seconds
        if np.max(t_sec) > 1e6:
             t_sec = t_sec / 1e9

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        # Plot Accelerometer
        ax1.plot(t_sec, acc[:, 0], label='Acc X', alpha=0.8)
        ax1.plot(t_sec, acc[:, 1], label='Acc Y', alpha=0.8)
        ax1.plot(t_sec, acc[:, 2], label='Acc Z', alpha=0.8)
        ax1.set_ylabel('Acceleration (m/s²)')
        ax1.set_title('Raw Accelerometer Readings')
        ax1.legend()
        ax1.grid(True)

        # Plot Gyroscope
        ax2.plot(t_sec, gyro[:, 0], label='Gyro X', alpha=0.8)
        ax2.plot(t_sec, gyro[:, 1], label='Gyro Y', alpha=0.8)
        ax2.plot(t_sec, gyro[:, 2], label='Gyro Z', alpha=0.8)
        ax2.set_ylabel('Angular Vel (rad/s)')
        ax2.set_xlabel('Time (seconds)')
        ax2.set_title('Raw Gyroscope Readings')
        ax2.legend()
        ax2.grid(True)

        plt.suptitle('IMU Data Visualization (at ~200Hz)', fontsize=14)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Example usage:
    sample_file = Path("data/datasets/euroc/MH_01_easy/imu0/data.csv")
    if sample_file.exists():
        reader = IMUDataReader(sample_file)
        data = reader.load_data()
        print(f"Loaded {len(data['timestamps'])} measurements.")
        IMUDataReader.plot_raw_streams(data, num_samples=2000)
    else:
        print(f"Dataset {sample_file} not found. Ensure dataset is downloaded.")
