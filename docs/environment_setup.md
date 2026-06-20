# Environment Setup for Inertial Ghost

## Hardware & Tooling Requirements
* **OS:** Windows
* **Python:** 3.11+
* **IDE:** VSCode
* **VCS:** Git for Windows

## Dependency Installation (AMD-Optimized Wheels)

To ensure maximum compatibility and performance on Windows with AMD hardware, we install specific components using the `--only-binary=:all:` flag. This forces `pip` to use pre-compiled binaries instead of attempting to build from source, which can often fail or be unoptimized on Windows.

Run the following command in your terminal/command prompt to install all required libraries:

```bash
pip install --only-binary=:all: numpy scipy
pip install opencv-python filterpy plotly streamlit pandas h5py pyserial matplotlib evo
```

## Hardware Verification (OpenCL for Radeon Graphics)

OpenCV can leverage OpenCL to accelerate certain operations using your integrated Radeon graphics. To verify if OpenCL is enabled and available for OpenCV to use, run this Python snippet:

```python
import cv2

def verify_opencl_status():
    # Attempt to enable OpenCL
    cv2.ocl.setUseOpenCL(True)
    
    # Check if it was successfully enabled
    if cv2.ocl.useOpenCL():
        print("✅ OpenCL is ENABLED and available for OpenCV.")
        # Print device information if possible
        try:
            device = cv2.ocl.Device.getDefault()
            print(f"Device Name: {device.name()}")
            print(f"Device Vendor: {device.vendorName()}")
            print(f"Device Version: {device.version()}")
        except Exception as e:
            print(f"Could not retrieve specific device info: {e}")
    else:
        print("❌ OpenCL is NOT enabled or NOT available.")

if __name__ == "__main__":
    verify_opencl_status()
```

Run this script to confirm your setup is utilizing the available AMD graphics acceleration.
