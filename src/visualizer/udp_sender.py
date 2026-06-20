import socket
import json
import time

# ── Coordinate calibration ─────────────────────────────────────────
# HOW TO CALIBRATE (do this once after changing city):
# 1. Run the simulator with CALIBRATION_MODE = True
# 2. The drone will fly to the 4 corners of the Python grid (0,0), (100,0), (0,100), (100,100)
# 3. Watch where it appears in Unity and adjust the values below
# 4. Set CALIBRATION_MODE = False for normal operation

CALIBRATION_MODE = False

# These are the Unity world coordinates of the Python grid corners.
# To find correct values:
#   - In Unity, place an empty GameObject at the CENTRE of the city streets
#   - Read its X and Z position from Inspector
#   - The city centre in Python coords is (50, 50)
#   - So: CITY_CENTRE_UNITY_X = that X value
#          CITY_CENTRE_UNITY_Z = that Z value
#   - Then estimate city radius from visual inspection

CITY_CENTRE_UNITY_X = -343.98   # X of city centre in Unity world space
CITY_CENTRE_UNITY_Z = 11.53  # Z of city centre in Unity world space
CITY_RADIUS_X       = 159.87   # half-width of city in Unity units
CITY_RADIUS_Z       =  88.47   # half-depth of city in Unity units

# Derived scale and offset (do not edit these directly)
SIM_WORLD_SIZE = 100.0
SCALE_X  = (CITY_RADIUS_X * 2) / SIM_WORLD_SIZE   # Unity units per Python unit
SCALE_Y  = (CITY_RADIUS_Z * 2) / SIM_WORLD_SIZE
OFFSET_X = CITY_CENTRE_UNITY_X - CITY_RADIUS_X     # Unity X when Python X = 0
OFFSET_Z = CITY_CENTRE_UNITY_Z - CITY_RADIUS_Z     # Unity Z when Python Y = 0
# ───────────────────────────────────────────────────────────────────


class UDPSender:
    def __init__(self, host='127.0.0.1', port=5005):
        self.host = host
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def send_state(
        self,
        state_vector,
        is_ghost_mode=False,
        gps_signal=1.0,
        target_x=50.0,
        target_y=50.0,
        target_z=0.0,
        imu_x=0.0,
        imu_y=0.0,
        frame=0,
        total_frames=900,
        mission_done=False,
    ):
        """
        Sends the full EKF state plus all fields Unity needs.

        state_vector: [px, py, pz, vx, vy, vz, qw, qx, qy, qz,
                       bax, bay, baz, bgx, bgy, bgz]
        """
        data = {
            # ── 15-state EKF vector ──────────────────────────────
            "px":  float(state_vector[0]),
            "py":  float(state_vector[1]),
            "pz":  float(state_vector[2]),
            "vx":  float(state_vector[3]),
            "vy":  float(state_vector[4]),
            "vz":  float(state_vector[5]),
            "qw":  float(state_vector[6]),
            "qx":  float(state_vector[7]),
            "qy":  float(state_vector[8]),
            "qz":  float(state_vector[9]),
            "bax": float(state_vector[10]),
            "bay": float(state_vector[11]),
            "baz": float(state_vector[12]),
            "bgx": float(state_vector[13]),
            "bgy": float(state_vector[14]),
            "bgz": float(state_vector[15]),

            # ── Navigation state ─────────────────────────────────
            "is_ghost":   bool(is_ghost_mode),
            "gps_signal": float(gps_signal),

            # ── Target position (Python 0-100 coords) ────────────
            "target_x": float(target_x),
            "target_y": float(target_y),
            "target_z": float(target_z),

            # ── IMU drift position (for orange ghost drone) ───────
            "imu_x": float(imu_x),
            "imu_y": float(imu_y),

            # ── Simulation progress ───────────────────────────────
            "frame":        int(frame),
            "total_frames": int(total_frames),
            "mission_done": bool(mission_done),

            # ── Coordinate mapping (Unity reads these every frame) ─
            # Unity uses these to convert Python 0-100 coords to
            # its own world space automatically.
            "scale_x":  SCALE_X,
            "scale_y":  SCALE_Y,
            "offset_x": OFFSET_X,
            "offset_z": OFFSET_Z,
        }

        msg = json.dumps(data).encode('utf-8')
        try:
            self.sock.sendto(msg, (self.host, self.port))
        except BlockingIOError:
            pass  # Socket buffer full — drop packet, next frame arrives soon

    def close(self):
        self.sock.close()


# ── Global instance for easy importing ────────────────────────────────────
_sender = UDPSender()


def send_state(
    state_vector,
    is_ghost_mode=False,
    gps_signal=1.0,
    target_x=50.0,
    target_y=50.0,
    target_z=0.0,
    imu_x=0.0,
    imu_y=0.0,
    frame=0,
    total_frames=900,
    mission_done=False,
):
    """
    Drop-in replacement for the old send_state().
    Call this from demo_simulator.py each frame.

    Minimal usage (only required change from old code):
        send_state(state_vector, is_ghost_mode=True)

    Full usage (recommended):
        send_state(
            state_vector,
            is_ghost_mode=is_ghost,
            gps_signal=gps_sig,
            target_x=target[0],
            target_y=target[1],
            imu_x=imu_pos[0],
            imu_y=imu_pos[1],
            frame=current_frame,
            total_frames=TOTAL_FRAMES,
            mission_done=dist_to_target < 3.0,
        )
    """
    _sender.send_state(
        state_vector,
        is_ghost_mode=is_ghost_mode,
        gps_signal=gps_signal,
        target_x=target_x,
        target_y=target_y,
        target_z=target_z,
        imu_x=imu_x,
        imu_y=imu_y,
        frame=frame,
        total_frames=total_frames,
        mission_done=mission_done,
    )


# ── Calibration tool ─────────────────────────────────────────────────────

def run_calibration():
    """
    Flies drone to 4 corners of the grid so you can see where
    they land in Unity and adjust CITY_CENTRE and CITY_RADIUS values.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    corners = [(5, 5), (95, 5), (5, 95), (95, 95)]
    labels  = ['Bottom-Left', 'Bottom-Right', 'Top-Left', 'Top-Right']
    for (px, py), label in zip(corners, labels):
        print(f"[CAL] Flying to {label} corner: Python ({px},{py})")
        pkt = {
            'px': px, 'py': py, 'pz': 10.0,
            'vx': 0, 'vy': 0, 'vz': 0,
            'qw': 1, 'qx': 0, 'qy': 0, 'qz': 0,
            'bax': 0, 'bay': 0, 'baz': 0, 'bgx': 0, 'bgy': 0, 'bgz': 0,
            'is_ghost': False, 'gps_signal': 1.0,
            'target_x': px, 'target_y': py, 'target_z': 0,
            'imu_x': px, 'imu_y': py,
            'frame': 0, 'total_frames': 100, 'mission_done': False,
            'scale_x': SCALE_X, 'scale_y': SCALE_Y,
            'offset_x': OFFSET_X, 'offset_z': OFFSET_Z,
        }
        for _ in range(90):  # hold at corner for 3 seconds
            s.sendto(json.dumps(pkt).encode(), ('localhost', 5005))
            time.sleep(1 / 30)
        print(f"[CAL] Where did the drone appear in Unity? Note the position.")
        input("[CAL] Press Enter to fly to next corner...")
    print("[CAL] Calibration complete. Adjust CITY_CENTRE_UNITY_X/Z and CITY_RADIUS_X/Z in udp_sender.py")
    s.close()


if __name__ == '__main__' and CALIBRATION_MODE:
    run_calibration()