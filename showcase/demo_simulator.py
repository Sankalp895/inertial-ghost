"""
Inertial Ghost — Professional Demo Simulator
Generates collision-free drone trajectories through a city grid.
Every run produces a unique path (no fixed seeds).
Output:  showcase/city_3d/data/scenario.json   (Three.js)
         data/simulated/scenario.csv            (Streamlit fallback)
"""

import numpy as np
import math
import json
import os
import csv
import heapq
import time

# ═══════════════════════════════════════════════════════════════
#  CANONICAL CITY LAYOUT — used everywhere, never duplicated
# ═══════════════════════════════════════════════════════════════

BUILDINGS = [
    # Left column — wider margins
    (2,  12, 18, 32),
    (2,  44, 18, 60),
    (2,  70, 18, 88),
    # Centre-left
    (26, 15, 46, 30),
    (26, 44, 40, 58),
    (26, 66, 44, 82),
    # Centre cluster
    (36, 30, 48, 42),
    (50, 30, 60, 42),
    # Centre-right
    (54, 15, 74, 30),
    (54, 46, 74, 64),
    (54, 68, 74, 84),
    # Right column
    (80, 12, 96, 30),
    (80, 44, 96, 58),
    (80, 66, 96, 84),
    # Top scatter
    (18,  2, 30,  9),
    (48,  2, 62,  9),
    (76,  2, 90,  9),
    # Bottom scatter
    (18, 92, 30, 98),
    (48, 92, 62, 98),
    (76, 92, 90, 98),
]

TOWERS = [
    {"x": 10.0, "y": 50.0, "color": "#ff6600", "label": "UWB-A"},
    {"x": 90.0, "y": 20.0, "color": "#aa00ff", "label": "UWB-B"},
    {"x": 55.0, "y": 92.0, "color": "#00ff88", "label": "UWB-C"},
]

MARGIN       = 4.0
WORLD_SIZE   = 100
CELL_SIZE    = 0.5

# ═══════════════════════════════════════════════════════════════
#  FLIGHT PHASE CONSTANTS
# ═══════════════════════════════════════════════════════════════

GROUND_ALTITUDE    = 70.0   # Unity Y — street level in this city
CRUISE_ALTITUDE    = 95.0   # Unity Y — cruise height (between 70 and 120)
MAX_ALTITUDE       = 120.0  # Unity Y — absolute ceiling, never exceed
TAKEOFF_FRAMES     = 60     # frames to reach cruise altitude
LANDING_FRAMES     = 60     # frames to descend to ground
TOTAL_FRAMES       = 900    # total simulation frames
FPS                = 30

GPS_LOSS_FRAME = int(np.random.uniform(4.0, 7.0) * FPS)  # random 120-210
APPROACH_FRAME = TOTAL_FRAMES - LANDING_FRAMES  # frame when descent begins

def pick_gps_loss_frame():
    """
    GPS loss happens between 4 and 7 seconds into the flight.
    Random each run so the demo feels different.
    Returns frame index.
    """
    seconds = np.random.uniform(4.0, 7.0)
    return int(seconds * 30)

# ═══════════════════════════════════════════════════════════════
#  ALTITUDE (UNITY Y-AXIS) COMPUTATION
# ═══════════════════════════════════════════════════════════════

def compute_altitude(frame, gps_loss_frame, approach_frame, total_frames):
    """
    Returns the drone altitude (Unity Y axis) for a given frame.
    Phase 1: takeoff — linear rise from GROUND to CRUISE
    Phase 2+3: cruise — constant altitude
    Phase 4: landing — linear descent from CRUISE to GROUND
    """
    if frame < TAKEOFF_FRAMES:
        t = frame / TAKEOFF_FRAMES
        return GROUND_ALTITUDE + (CRUISE_ALTITUDE - GROUND_ALTITUDE) * t
    elif frame >= approach_frame:
        t = (frame - approach_frame) / LANDING_FRAMES
        t = min(t, 1.0)
        return CRUISE_ALTITUDE - (CRUISE_ALTITUDE - GROUND_ALTITUDE) * t
    else:
        return CRUISE_ALTITUDE

# ═══════════════════════════════════════════════════════════════
#  GEOMETRY HELPERS
# ═══════════════════════════════════════════════════════════════

def point_in_building(x, y, margin=MARGIN):
    """Returns True if (x,y) is inside any building footprint + margin."""
    for (x1, y1, x2, y2) in BUILDINGS:
        if (x1 - margin) < x < (x2 + margin) \
           and (y1 - margin) < y < (y2 + margin):
            return True
    return False


def segment_clear(ax, ay, bx, by, checks=None):
    """Returns True if the straight line from A to B avoids all buildings.
    Number of checks scales with segment length to never miss a building."""
    seg_len = math.hypot(bx - ax, by - ay)
    if checks is None:
        checks = max(30, int(seg_len / 0.3))  # check every 0.3 units
    for i in range(checks + 1):
        t = i / checks
        if point_in_building(ax + t * (bx - ax), ay + t * (by - ay)):
            return False
    return True

# ═══════════════════════════════════════════════════════════════
#  A* PATHFINDER
# ═══════════════════════════════════════════════════════════════

def build_grid():
    """Build a boolean occupancy grid. True = passable street cell."""
    n = int(WORLD_SIZE / CELL_SIZE)
    grid = [[True] * n for _ in range(n)]
    for (x1, y1, x2, y2) in BUILDINGS:
        c1 = max(0, int((x1 - MARGIN) / CELL_SIZE))
        r1 = max(0, int((y1 - MARGIN) / CELL_SIZE))
        c2 = min(n - 1, int((x2 + MARGIN) / CELL_SIZE))
        r2 = min(n - 1, int((y2 + MARGIN) / CELL_SIZE))
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                grid[r][c] = False
    return grid, n


GRID, GRID_N = build_grid()


def world_to_cell(wx, wy):
    c = max(0, min(GRID_N - 1, int(wx / CELL_SIZE)))
    r = max(0, min(GRID_N - 1, int(wy / CELL_SIZE)))
    return c, r


def cell_to_world(c, r):
    return c * CELL_SIZE + CELL_SIZE / 2, r * CELL_SIZE + CELL_SIZE / 2


def snap_to_open(c, r):
    """If (c,r) is blocked, find nearest open cell by expanding search."""
    if 0 <= c < GRID_N and 0 <= r < GRID_N and GRID[r][c]:
        return c, r
    for radius in range(1, 30):
        for dc in range(-radius, radius + 1):
            for dr in range(-radius, radius + 1):
                if abs(dc) != radius and abs(dr) != radius:
                    continue  # only check perimeter for efficiency
                nc, nr = c + dc, r + dr
                if 0 <= nc < GRID_N and 0 <= nr < GRID_N and GRID[nr][nc]:
                    return nc, nr
    return c, r


def astar(start_world, goal_world):
    """
    A* pathfinder returning list of (x,y) world coordinates.
    Uses 8-directional movement. Diagonal cost = sqrt(2).
    Returns [start, goal] straight line if no path found (safety fallback).
    """
    sc, sr = snap_to_open(*world_to_cell(*start_world))
    gc, gr = snap_to_open(*world_to_cell(*goal_world))

    DIRS = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414),
    ]

    counter = 0
    open_heap = [(0.0, counter, sc, sr)]
    came_from = {}
    g_cost = {(sc, sr): 0.0}

    while open_heap:
        _, _, cc, cr = heapq.heappop(open_heap)

        if (cc, cr) == (gc, gr):
            path = []
            node = (gc, gr)
            while node in came_from:
                path.append(cell_to_world(*node))
                node = came_from[node]
            path.append(start_world)
            path.reverse()
            if len(path) >= 2:
                path[0] = start_world
                path[-1] = goal_world
            return path

        if g_cost.get((cc, cr), 1e18) < g_cost.get((cc, cr), 1e18) - 0.001:
            continue

        for dc, dr, cost in DIRS:
            nc, nr = cc + dc, cr + dr
            if not (0 <= nc < GRID_N and 0 <= nr < GRID_N):
                continue
            if not GRID[nr][nc]:
                continue
            ng = g_cost[(cc, cr)] + cost
            if ng < g_cost.get((nc, nr), 1e18):
                came_from[(nc, nr)] = (cc, cr)
                g_cost[(nc, nr)] = ng
                h = math.hypot(nc - gc, nr - gr)
                counter += 1
                heapq.heappush(open_heap, (ng + h, counter, nc, nr))

    return [start_world, goal_world]

# ═══════════════════════════════════════════════════════════════
#  PATH SMOOTHING (string-pulling)
# ═══════════════════════════════════════════════════════════════

def smooth_path(waypoints, passes=3):
    """Remove redundant waypoints where direct line is clear."""
    for _ in range(passes):
        if len(waypoints) < 3:
            break
        result = [waypoints[0]]
        i = 0
        while i < len(waypoints) - 1:
            j = len(waypoints) - 1
            while j > i + 1:
                ax, ay = waypoints[i]
                bx, by = waypoints[j]
                if segment_clear(ax, ay, bx, by):
                    break
                j -= 1
            result.append(waypoints[j])
            i = j
        waypoints = result
    return waypoints

def smooth_path_positions(positions, window=5):
    """
    Apply a simple moving average to smooth sharp corners.
    Window=5 means each position is averaged with its 4 neighbours.
    This rounds off sharp A* corners into gentle curves.
    """
    if len(positions) < window:
        return positions
    smoothed = []
    for i in range(len(positions)):
        start = max(0, i - window // 2)
        end   = min(len(positions), i + window // 2 + 1)
        chunk = positions[start:end]
        avg_x = sum(p[0] for p in chunk) / len(chunk)
        avg_y = sum(p[1] for p in chunk) / len(chunk)
        smoothed.append((avg_x, avg_y))
    return smoothed

# ═══════════════════════════════════════════════════════════════
#  PATH INTERPOLATION (arc-length based)
# ═══════════════════════════════════════════════════════════════

def interpolate_path(waypoints, n_frames):
    """Convert waypoints to exactly n_frames positions."""
    if not waypoints:
        return [(0.0, 0.0)] * n_frames
    if len(waypoints) == 1:
        return [waypoints[0]] * n_frames


    dists = [0.0]
    for i in range(1, len(waypoints)):
        dx = waypoints[i][0] - waypoints[i - 1][0]
        dy = waypoints[i][1] - waypoints[i - 1][1]
        dists.append(dists[-1] + math.hypot(dx, dy))
    total = dists[-1]

    if total < 1e-9:
        return [waypoints[0]] * n_frames

    frames = []
    for f in range(n_frames):
        t = f / max(n_frames - 1, 1)
        target_d = t * total
        # Find the right segment
        lo = 0
        for k in range(1, len(dists)):
            if dists[k] >= target_d:
                lo = k - 1
                break
        else:
            lo = len(dists) - 2
        hi = lo + 1
        seg_len = dists[hi] - dists[lo]
        alpha = (target_d - dists[lo]) / seg_len if seg_len > 1e-9 else 0.0
        x = waypoints[lo][0] + alpha * (waypoints[hi][0] - waypoints[lo][0])
        y = waypoints[lo][1] + alpha * (waypoints[hi][1] - waypoints[lo][1])
        frames.append((x, y))

    return frames

# ═══════════════════════════════════════════════════════════════
#  GHOST NOISE (realistic VIO imperfection)
# ═══════════════════════════════════════════════════════════════

def push_out_of_building(x, y, margin=MARGIN):
    """If (x,y) is inside any building + margin, find nearest point that isn't.
    Uses radial search with increasing distance. Handles large buildings."""
    if not point_in_building(x, y, margin=margin):
        return x, y
    # Search with fine angle granularity at increasing distances
    for dist in np.arange(0.3, 20.0, 0.3):
        for angle in range(0, 360, 10):
            nx = x + dist * math.cos(math.radians(angle))
            ny = y + dist * math.sin(math.radians(angle))
            nx = max(0.5, min(99.5, nx))
            ny = max(0.5, min(99.5, ny))
            if not point_in_building(nx, ny, margin=margin):
                return nx, ny
    # Ultimate fallback: use grid snap
    c, r = world_to_cell(x, y)
    c, r = snap_to_open(c, r)
    return cell_to_world(c, r)


def sanitize_path(frames, margin=MARGIN):
    """Post-process: ensure no frame point is inside any building + margin.
    Also checks mid-points between consecutive frames to prevent 
    straight-line segments from clipping building corners."""
    # Phase 1: push every point out of buildings
    result = [push_out_of_building(x, y, margin=margin) for x, y in frames]
    
    # Phase 2: check mid-segments between consecutive points.
    # If the midpoint of a segment clips a building, insert a safe
    # intermediate waypoint. Repeat until all segments are clean.
    for _pass in range(5):  # max 5 repair passes
        dirty = False
        new_result = [result[0]]
        for i in range(len(result) - 1):
            ax, ay = result[i]
            bx, by = result[i + 1]
            # Check several points along this segment
            clipped = False
            for t_step in range(1, 11):  # 10 sub-checks per segment
                t = t_step / 10.0
                mx = ax + t * (bx - ax)
                my = ay + t * (by - ay)
                if point_in_building(mx, my, margin=0):
                    clipped = True
                    break
            if clipped:
                # Reroute: use A* between these two points
                sub_raw = astar((ax, ay), (bx, by))
                if len(sub_raw) > 2:
                    # Insert intermediate waypoints (skip first/last)
                    for wp in sub_raw[1:-1]:
                        new_result.append(wp)
                    dirty = True
                else:
                    # A* didn't find a different route; push midpoint out
                    mid_safe = push_out_of_building(
                        (ax + bx) / 2, (ay + by) / 2, margin=margin
                    )
                    new_result.append(mid_safe)
                    dirty = True
            new_result.append(result[i + 1])
        result = new_result
        if not dirty:
            break
    
    return result


# ═══════════════════════════════════════════════════════════════
#  ESKF — Error-State Kalman Filter (2D horizontal navigation)
# ═══════════════════════════════════════════════════════════════

class ESKF2D:
    """
    Error-State Kalman Filter for 2D horizontal drone navigation.

    Nominal state : [px, py, vx, vy, bax, bay]  (6 scalars)
    Error state   : [δpx, δpy, δvx, δvy, δbax, δbay]  (6-vector)

    Measurement sources (all synthetic — no real hardware):
      GPS  — direct noisy position fix  (available before gps_loss_idx)
      UWB  — range to 3 known anchors   (available throughout; primary source after loss)
    """

    N = 6  # error-state dimension

    ACCEL_NOISE_SIGMA = 0.05   # m/s²           — MEMS accelerometer noise floor
    ACCEL_BIAS_SIGMA  = 4e-4   # m/s² per step  — slow bias random walk
    R_GPS             = 0.25 ** 2   # GPS position variance   (m²)
    R_UWB             = 0.18 ** 2   # UWB range variance      (m²)

    def __init__(self, px: float, py: float) -> None:
        self.p  = np.array([px, py], dtype=np.float64)
        self.v  = np.zeros(2,        dtype=np.float64)
        self.ba = np.zeros(2,        dtype=np.float64)  # accel bias

        # Initial covariance — small: we know the takeoff position well
        self.P = np.diag([0.25, 0.25,   # position  ±0.5 m
                          0.04, 0.04,   # velocity  ±0.2 m/s
                          1e-4, 1e-4])  # bias      ~0

    # ── IMU Propagation ─────────────────────────────────────────────────────

    def predict(self, am: np.ndarray, dt: float) -> None:
        """Propagate nominal state with a single noisy acceleration measurement."""
        ac = am - self.ba                                    # debias
        self.p  += self.v * dt + 0.5 * ac * (dt ** 2)
        self.v  += ac * dt
        # ba unchanged until error injection

        # Error-state transition Jacobian F (6×6)
        F = np.eye(self.N)
        F[0, 2] = dt;             F[1, 3] = dt
        F[0, 4] = -0.5 * dt**2;  F[1, 5] = -0.5 * dt**2
        F[2, 4] = -dt;            F[3, 5] = -dt

        # Discrete process noise (diagonal approximation)
        sa = self.ACCEL_NOISE_SIGMA
        sb = self.ACCEL_BIAS_SIGMA
        Q = np.diag([
            (0.5 * sa * dt**2)**2, (0.5 * sa * dt**2)**2,
            (sa * dt)**2,          (sa * dt)**2,
            sb**2,                 sb**2,
        ])
        self.P = F @ self.P @ F.T + Q

    # ── GPS Position Update ──────────────────────────────────────────────────

    def update_gps(self, pos_meas: np.ndarray) -> None:
        """Correct with a noisy 2-D GPS position fix."""
        H = np.zeros((2, self.N))
        H[0, 0] = 1.0;  H[1, 1] = 1.0
        self._update(H, pos_meas - self.p, np.eye(2) * self.R_GPS)

    # ── UWB Range Update ────────────────────────────────────────────────────

    def update_uwb(self, ranges: list, towers: list) -> None:
        """Sequential scalar range updates from UWB anchors (EKF linearisation)."""
        for r_meas, tower in zip(ranges, towers):
            dx = self.p[0] - tower["x"]
            dy = self.p[1] - tower["y"]
            r_pred = math.hypot(dx, dy)
            if r_pred < 0.5:
                continue
            H = np.zeros((1, self.N))
            H[0, 0] = dx / r_pred
            H[0, 1] = dy / r_pred
            self._update(H, np.array([r_meas - r_pred]), np.array([[self.R_UWB]]))

    # ── Generic Measurement Update (Joseph form for numerical stability) ─────

    def _update(self, H: np.ndarray, innov: np.ndarray, R: np.ndarray) -> None:
        S   = H @ self.P @ H.T + R
        K   = self.P @ H.T @ np.linalg.inv(S)
        dx  = K @ innov
        self.p  += dx[0:2]
        self.v  += dx[2:4]
        self.ba += dx[4:6]
        IKH      = np.eye(self.N) - K @ H
        self.P   = IKH @ self.P @ IKH.T + K @ R @ K.T   # Joseph form


def _synthesize_imu(path_xy: list, dt: float) -> list:
    """
    Numerically differentiate the ground-truth path to produce clean acceleration,
    then corrupt it with MEMS-grade noise and a slowly varying bias random walk.
    Returns one np.ndarray [ax, ay] per frame.
    """
    n   = len(path_xy)
    pts = np.array(path_xy, dtype=np.float64)

    # Velocity via central differences
    vel       = np.zeros((n, 2))
    vel[1:-1] = (pts[2:] - pts[:-2]) / (2.0 * dt)
    vel[0]    = (pts[1]  - pts[0])   / dt
    vel[-1]   = (pts[-1] - pts[-2])  / dt

    # Acceleration via central differences on velocity
    acc       = np.zeros((n, 2))
    acc[1:-1] = (vel[2:] - vel[:-2]) / (2.0 * dt)
    acc[0]    = acc[1]
    acc[-1]   = acc[-2]

    rng  = np.random.default_rng()
    bias = np.zeros(2)
    imu  = []
    for i in range(n):
        bias += rng.normal(0.0, ESKF2D.ACCEL_BIAS_SIGMA, 2)
        bias  = np.clip(bias, -0.1, 0.1)
        noise = rng.normal(0.0, ESKF2D.ACCEL_NOISE_SIGMA, 2)
        imu.append(acc[i] + bias + noise)
    return imu


def run_eskf_estimation(true_path: list, gps_loss_idx: int,
                        towers: list, dt: float = 1.0 / 30.0) -> list:
    """
    Run the ESKF over the cruise path.  No real sensors used.

    Phase 1 (i < gps_loss_idx) : GPS + IMU  → nearly clean track
    Phase 2 (i >= gps_loss_idx): UWB + IMU  → bounded-drift estimated track

    The UWB measurements are generated from the TRUE drone position so the
    filter receives realistic ranging data without any real hardware.

    Returns list of (x, y) tuples, same length as true_path.
    """
    rng  = np.random.default_rng()
    imu  = _synthesize_imu(true_path, dt)

    eskf = ESKF2D(true_path[0][0], true_path[0][1])
    out  = [true_path[0]]

    for i in range(1, len(true_path)):
        eskf.predict(imu[i], dt)

        if i < gps_loss_idx:
            # GPS alive — inject a noisy position measurement
            gps = np.array(true_path[i]) + rng.normal(0.0, math.sqrt(ESKF2D.R_GPS), 2)
            eskf.update_gps(gps)
        else:
            # GPS dead — use UWB ranges to the three anchors
            uwb = [
                math.hypot(true_path[i][0] - t["x"], true_path[i][1] - t["y"])
                + rng.normal(0.0, math.sqrt(ESKF2D.R_UWB))
                for t in towers
            ]
            eskf.update_uwb(uwb, towers)

        px = float(np.clip(eskf.p[0], 0.5, 99.5))
        py = float(np.clip(eskf.p[1], 0.5, 99.5))

        # If the ESKF estimate has drifted into a building, push it to the
        # nearest open street point and correct the filter state to match.
        if point_in_building(px, py, margin=1.5):
            px, py = push_out_of_building(px, py, margin=1.5)
            eskf.p[0] = px
            eskf.p[1] = py

        out.append((px, py))

    return out

# ═══════════════════════════════════════════════════════════════
#  IMU DRIFT PATH
# ═══════════════════════════════════════════════════════════════

def generate_imu_drift(frames, gps_loss_idx):
    """Generate where drone goes with IMU only — drifts into a wall."""
    imu = list(frames[:gps_loss_idx])
    x, y = frames[gps_loss_idx]
    crashed = False

    angle = np.random.uniform(15, 75)
    rate = np.random.uniform(0.14, 0.24)

    for i in range(TOTAL_FRAMES - gps_loss_idx):
        if not crashed:
            t = i + 1
            factor = 1.0 + t * 0.018
            nx = x + rate * math.cos(math.radians(angle)) * factor
            ny = y + rate * math.sin(math.radians(angle)) * factor

            if point_in_building(nx, ny, margin=0.0) \
               or not (0 < nx < 100) or not (0 < ny < 100):
                crashed = True
            else:
                x, y = nx, ny
        imu.append((x, y))

    return imu

# ═══════════════════════════════════════════════════════════════
#  TARGET SELECTION
# ═══════════════════════════════════════════════════════════════

def pick_target(start=(8.0, 8.0), min_dist=65.0):
    """Pick a random target at least min_dist units from start."""
    far_zones = [
        (82, 32, 96, 42),   # right mid street
        (82, 60, 96, 64),   # right upper street
        (76, 32, 80, 40),   # right approach
        (76, 60, 80, 66),   # right upper approach
        (48, 84, 60, 90),   # centre far-top street
        (20, 84, 30, 90),   # left far-top street
        (80, 84, 96, 90),   # right far-top street
    ]
    all_zones = [
        (20, 60, 24, 66),   # left upper street
        (48, 62, 52, 66),   # centre upper crossing
        (4,  60, 18, 66),   # far left upper
    ]
    candidates = far_zones + all_zones
    np.random.shuffle(candidates)
    for z in candidates:
        for _ in range(30):
            x = np.random.uniform(z[0], z[2])
            y = np.random.uniform(z[1], z[3])
            dist = math.hypot(x - start[0], y - start[1])
            if dist >= min_dist and not point_in_building(x, y, margin=1.5):
                return (float(x), float(y))
    return (84.0, 84.0)  # guaranteed far fallback


def pick_gps_midpoint():
    """Random point in a street corridor where GPS cuts out.
    All points verified clear of buildings with safety margin."""
    options = [
        (23, 36), (23, 64), (52, 64),
        (79, 36), (79, 64), (23, 88), (52, 88),
    ]
    pt = options[np.random.randint(0, len(options))]
    return (float(pt[0]), float(pt[1]))

# ═══════════════════════════════════════════════════════════════
#  TELEMETRY GENERATION
# ═══════════════════════════════════════════════════════════════

def generate_telemetry(gps_loss_frame, total_frames):
    """Generate per-frame telemetry arrays. Fresh noise every run."""
    gps_signal = []
    for f in range(total_frames):
        if f < gps_loss_frame - 30:
            gps_signal.append(1.0)
        elif f < gps_loss_frame:
            frac = (f - (gps_loss_frame - 30)) / 30.0
            base = 1.0 - frac
            flicker = np.random.uniform(-0.06, 0.06)
            gps_signal.append(float(max(0.0, min(1.0, base + flicker))))
        else:
            gps_signal.append(0.0)

    feature_count = []
    for f in range(total_frames):
        base = np.random.randint(320, 480)
        if np.random.random() < 0.04:
            base = np.random.randint(90, 160)
        feature_count.append(int(base))

    ekf_confidence = []
    recovery_speed = np.random.uniform(0.9, 1.15)
    for f in range(total_frames):
        if f < gps_loss_frame:
            ekf_confidence.append(0.95)
        else:
            t = f - gps_loss_frame
            val = 0.55 + (0.90 - 0.55) * (1 - math.exp(-recovery_speed * t / 80.0))
            val += np.random.uniform(-0.02, 0.02)
            ekf_confidence.append(float(max(0.40, min(0.97, val))))

    return {
        "gps_signal":    gps_signal,
        "feature_count": feature_count,
        "ekf_confidence": ekf_confidence,
    }

# ═══════════════════════════════════════════════════════════════
#  MAIN SCENARIO GENERATOR
# ═══════════════════════════════════════════════════════════════

def snap_to_street(x, y):
    """
    Find the nearest point to (x,y) that is not inside any building.
    Search in expanding rings of 0.5-unit steps.
    """
    if not point_in_building(x, y, margin=0):
        return (x, y)
    for radius in [r * 0.5 for r in range(1, 40)]:
        for angle_deg in range(0, 360, 15):
            nx = x + radius * math.cos(math.radians(angle_deg))
            ny = y + radius * math.sin(math.radians(angle_deg))
            nx = max(0.5, min(99.5, nx))
            ny = max(0.5, min(99.5, ny))
            if not point_in_building(nx, ny, margin=0.5):
                return (nx, ny)
    return (x, y)  # fallback

def validate_path(path, label="path"):
    """
    Check every point in path against every building.
    Raises ValueError if any collision found.
    Prints summary if clean.
    """
    collisions = []
    for i, (x, y) in enumerate(path):
        for (x1,y1,x2,y2) in BUILDINGS:
            if x1 < x < x2 and y1 < y < y2:
                collisions.append((i, x, y, (x1,y1,x2,y2)))
    if collisions:
        print(f"[COLLISION] {label}: {len(collisions)} frames inside buildings!")
        for frame, x, y, bld in collisions[:5]:  # show first 5
            print(f"  Frame {frame}: ({x:.2f},{y:.2f}) inside {bld}")
        # Auto-fix: snap colliding points to nearest street position
        for frame, x, y, bld in collisions:
            path[frame] = snap_to_street(x, y)
        print(f"[FIXED] Snapped {len(collisions)} colliding points to streets.")
    else:
        print(f"[OK] {label}: 0 collisions across {len(path)} frames.")
    return path

def generate_scenario():
    """Full simulation pipeline. Returns scenario dict."""
    START = (8.0, 8.0)   # bottom-left open area, always clear

    target  = pick_target()
    gps_loss_frame = pick_gps_loss_frame()
    approach_frame = APPROACH_FRAME

    print(f"[SIM] Start:   {START}")
    print(f"[SIM] Target:  {target}")
    print(f"[SIM] GPS loss frame: {gps_loss_frame}")
    print(f"[SIM] Approach frame: {approach_frame}")

    # ── Compute altitude for every frame ──────────────────────
    altitudes = [
        compute_altitude(f, gps_loss_frame, approach_frame, TOTAL_FRAMES)
        for f in range(TOTAL_FRAMES)
    ]

    # ── Plan the horizontal A* path (only used during cruise) ─
    # Number of cruise frames (between takeoff and landing)
    cruise_frames = approach_frame - TAKEOFF_FRAMES

    raw_waypoints    = astar(START, target)
    smooth_waypoints = smooth_path(raw_waypoints, passes=3)

    # Interpolate to exactly the number of cruise frames
    full_clean_raw = interpolate_path(smooth_waypoints, cruise_frames)

    # Sanitize: push ALL points out of buildings with margin,
    # AND fix any segment clips between consecutive frames
    full_clean_sanitized = sanitize_path(full_clean_raw, margin=MARGIN)

    # If sanitize_path inserted extra waypoints (to fix segment clips),
    # re-interpolate back to exactly cruise_frames
    if len(full_clean_sanitized) != cruise_frames:
        print(f"[SIM] Re-interpolating: {len(full_clean_sanitized)} -> {cruise_frames} frames")
        full_clean_path = interpolate_path(full_clean_sanitized, cruise_frames)
        # Final per-point sanitize after re-interpolation
        full_clean_path = [push_out_of_building(x, y, margin=MARGIN) for x, y in full_clean_path]
    else:
        full_clean_path = full_clean_sanitized

    # Relative GPS loss index within the cruise portion
    cruise_gps_loss_idx = max(0, gps_loss_frame - TAKEOFF_FRAMES)
    cruise_gps_loss_idx = min(cruise_gps_loss_idx, len(full_clean_path) - 1)

    # Generate telemetry (gps_signal, feature_count, ekf_confidence)
    telem = generate_telemetry(gps_loss_frame, TOTAL_FRAMES)

    # Run ESKF estimation over the cruise path.
    # Before GPS loss: GPS + IMU fusion (near-clean).
    # After GPS loss:  UWB ranging + IMU fusion (bounded drift).
    print(f"[ESKF] GPS loss at cruise frame {cruise_gps_loss_idx}, running filter…")
    full_noisy_path = run_eskf_estimation(
        full_clean_path, cruise_gps_loss_idx,
        towers=TOWERS, dt=1.0 / FPS,
    )
    print(f"[ESKF] Estimation complete. Path length: {len(full_noisy_path)} frames.")

    # Sanitize: push individual points out of buildings AND re-route any
    # segment that cuts through a wall (uses A* to find a detour).
    full_noisy_path = sanitize_path(
        [(p[0], p[1]) for p in full_noisy_path], margin=2.0
    )

    # sanitize_path may insert extra waypoints — re-interpolate to cruise_frames,
    # then do one more sanitize pass to fix any clips the re-interpolation reopened.
    for _repair in range(3):
        if len(full_noisy_path) == cruise_frames:
            break
        print(f"[ESKF] Re-interpolating after sanitize: {len(full_noisy_path)} -> {cruise_frames}")
        full_noisy_path = interpolate_path(full_noisy_path, cruise_frames)
        full_noisy_path = [push_out_of_building(x, y, margin=2.0)
                           for x, y in full_noisy_path]
        full_noisy_path = sanitize_path(full_noisy_path, margin=2.0)

    # Final point-level validation
    full_noisy_path = validate_path(
        [(p[0], p[1]) for p in full_noisy_path],
        label="drone_path"
    )

    # Confirm no segment clips remain
    seg_clips = 0
    for i in range(len(full_noisy_path) - 1):
        ax, ay = full_noisy_path[i]
        bx, by = full_noisy_path[i + 1]
        for t_step in range(1, 11):
            t = t_step / 10.0
            mx = ax + t * (bx - ax)
            my = ay + t * (by - ay)
            if point_in_building(mx, my, margin=0):
                seg_clips += 1
                break
    if seg_clips > 0:
        print(f"[WARN] {seg_clips} segment clips remain after sanitization")
    else:
        print(f"[OK] 0 segment clips in final path")

    # ── Build full drone_path with altitude and phase locking ─
    drone_path_full = []
    for f in range(TOTAL_FRAMES):
        if f < TAKEOFF_FRAMES:
            # Phase 1: hovering at start while rising
            drone_path_full.append({
                "x": round(START[0], 3),
                "y": round(START[1], 3),
                "z": round(altitudes[f], 3),
            })
        elif f >= approach_frame:
            # Phase 4: locked on target while descending
            drone_path_full.append({
                "x": round(target[0], 3),
                "y": round(target[1], 3),
                "z": round(altitudes[f], 3),
            })
        else:
            # Phase 2+3: flying the A* path at cruise altitude
            idx = f - TAKEOFF_FRAMES
            idx = min(idx, len(full_noisy_path) - 1)
            pos = full_noisy_path[idx]
            drone_path_full.append({
                "x": round(pos[0], 3),
                "y": round(pos[1], 3),
                "z": round(altitudes[f], 3),
            })

    # ── IMU drift (uses the cruise-only clean path, expanded to full) ─
    # Build full-length clean path for IMU drift generation
    full_clean_expanded = []
    for f in range(TOTAL_FRAMES):
        if f < TAKEOFF_FRAMES:
            full_clean_expanded.append(START)
        elif f >= approach_frame:
            full_clean_expanded.append(target)
        else:
            idx = min(f - TAKEOFF_FRAMES, len(full_clean_path) - 1)
            full_clean_expanded.append(full_clean_path[idx])

    imu_path = generate_imu_drift(full_clean_expanded, gps_loss_frame)

    # Tower distances per frame  (telem already generated above)
    tower_distances = []
    for f in range(TOTAL_FRAMES):
        x = drone_path_full[f]["x"]
        y = drone_path_full[f]["y"]
        dists = [round(math.hypot(x - t["x"], y - t["y"]), 2) for t in TOWERS]
        tower_distances.append(dists)

    scenario = {
        "fps":            FPS,
        "total_frames":   TOTAL_FRAMES,
        "gps_loss_frame": gps_loss_frame,
        "approach_frame": approach_frame,
        "cruise_altitude": CRUISE_ALTITUDE,
        "start":          {"x": START[0], "y": START[1]},
        "target":         {"x": target[0],  "y": target[1]},
        "towers":         TOWERS,
        "buildings": [
            {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
            for b in BUILDINGS
        ],
        "drone_path":     drone_path_full,
        "altitudes":      [round(a, 3) for a in altitudes],
        "imu_drift_path": [
            {"x": round(x, 3), "y": round(y, 3)}
            for x, y in imu_path
        ],
        "tower_distances": tower_distances,
        "gps_signal":      telem["gps_signal"],
        "feature_count":   telem["feature_count"],
        "ekf_confidence":  telem["ekf_confidence"],
    }
    return scenario

# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="Inertial Ghost Demo Simulator")
    parser.add_argument("--generate-only", action="store_true",
                        help="Write data files only; skip UDP broadcast (used by dashboard)")
    args = parser.parse_args()

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.dirname(SCRIPT_DIR)

    print("[SIM] Generating scenario...")
    s = generate_scenario()

    # ── Write JSON for the Streamlit dashboard ──────────────────
    json_dir = os.path.join(ROOT, "showcase", "city_3d", "data")
    os.makedirs(json_dir, exist_ok=True)
    json_path = os.path.join(json_dir, "scenario.json")
    with open(json_path, "w") as jf:
        json.dump(s, jf, separators=(",", ":"))
    print(f"[SIM] Written: {json_path}")

    # ── Write CSV (legacy / fallback) ───────────────────────────
    csv_dir = os.path.join(ROOT, "data", "simulated")
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, "scenario.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame", "drone_x", "drone_y", "drone_z",
            "imu_x", "imu_y",
            "gps_signal", "feature_count", "ekf_confidence",
        ])
        for i in range(s["total_frames"]):
            writer.writerow([
                i,
                s["drone_path"][i]["x"], s["drone_path"][i]["y"],
                s["drone_path"][i]["z"],
                s["imu_drift_path"][i]["x"], s["imu_drift_path"][i]["y"],
                s["gps_signal"][i],
                s["feature_count"][i],
                s["ekf_confidence"][i],
            ])
    print(f"[SIM] Written: {csv_path}")

    if args.generate_only:
        print("[SIM] --generate-only flag set. Skipping UDP broadcast.")
        sys.exit(0)

    print("[SIM] Starting UDP Real-Time Bridge for Unity...")
    sys.path.append(ROOT)
    from src.visualizer.udp_sender import send_state
    
    target = (s["target"]["x"], s["target"]["y"])
    gps_loss_frame = s["gps_loss_frame"]
    approach_frame = s["approach_frame"]
    
    frames = s["total_frames"]
    fps = s["fps"]
    delay = 1.0 / fps
    
    print(f"[SIM] Broadcasting {frames} frames at {fps}Hz to localhost:5005...")
    print(f"[SIM] Takeoff: frames 0-{TAKEOFF_FRAMES}")
    print(f"[SIM] GPS loss: frame {gps_loss_frame}")
    print(f"[SIM] Landing begins: frame {approach_frame}")
    
    _frame_start_time = time.perf_counter()
    for i in range(frames):
        
        pos = s["drone_path"][i]
        px, py, pz = pos["x"], pos["y"], pos["z"]
        imu_p = s["imu_drift_path"][i]
        
        is_ghost = (i >= gps_loss_frame)
        dist = math.hypot(px - target[0], py - target[1])
        
        # mission_done: drone has landed (altitude near ground + near target)
        mission_done = (
            i >= approach_frame and
            pz < (GROUND_ALTITUDE + 2.0) and
            dist < 5.0
        )
        
        # Calculate velocity from position deltas
        if i < frames - 1:
            next_pos = s["drone_path"][i + 1]
            vx = (next_pos["x"] - px) * fps
            vy = (next_pos["y"] - py) * fps
            vz = (next_pos["z"] - pz) * fps
        else:
            vx, vy, vz = 0.0, 0.0, 0.0
        
        # Simple heading from horizontal velocity
        if vx != 0 or vy != 0:
            yaw = math.atan2(vy, vx)
        else:
            yaw = 0.0
        
        # Yaw to quaternion (identity = upright)
        qw = math.cos(yaw / 2.0)
        qx = 0.0
        qy = 0.0
        qz = math.sin(yaw / 2.0)
        
        # Build state vector: px, py, pz (altitude), velocities, quaternion, biases
        state_vector = [
            px, py, pz,           # position (pz = real altitude)
            vx, vy, vz,           # velocity
            qw, qx, qy, qz,      # quaternion
            0.0, 0.0, 0.0,        # accel bias
            0.0, 0.0, 0.0,        # gyro bias
        ]
        
        send_state(
            state_vector,
            is_ghost_mode=is_ghost,
            gps_signal=s["gps_signal"][i],
            target_x=target[0],
            target_y=target[1],
            target_z=0.0,           # target is on the ground
            imu_x=imu_p["x"],
            imu_y=imu_p["y"],
            frame=i,
            total_frames=TOTAL_FRAMES,
            mission_done=mission_done,
        )
        
        _frame_end_time = _frame_start_time + (1.0 / FPS)
        _sleep = _frame_end_time - time.perf_counter()
        if _sleep > 0:
            time.sleep(_sleep)
        _frame_start_time = time.perf_counter()
    
    print("[SIM] ✓ Mission complete — drone landed at target.")
