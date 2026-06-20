<div align="center">

# 👻 Inertial Ghost

### GPS-Denied Autonomous Drone Navigation

*What happens when your drone loses GPS in the middle of a city?*
*Most drones crash. Inertial Ghost doesn't.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Godot](https://img.shields.io/badge/Godot-4.6.3-478CBF?style=for-the-badge&logo=godotengine&logoColor=white)](https://godotengine.org)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

</div>

---

## 🎬 Demo

> *Record your Godot simulation and drag-drop the video here. GitHub supports MP4 directly.*

<!-- Replace this with your actual demo video or GIF -->
```
┌─────────────────────────────────────────────┐
│                                             │
│          [ DEMO VIDEO / GIF HERE ]          │
│                                             │
│   Drop an MP4 or GIF into this README       │
│   on GitHub to embed it automatically       │
│                                             │
└─────────────────────────────────────────────┘
```

---

## 🤔 What is This? (For Everyone)

Imagine you're flying a drone to deliver a package across a city. Everything is going great — the drone knows exactly where it is using GPS, just like Google Maps on your phone.

**Then it flies between tall buildings.**

The GPS signal bounces off the walls, gets confused, and disappears. Your drone is now flying blind over a busy city.

**Inertial Ghost is the system that keeps the drone flying safely even after GPS is completely gone.**

It does this by combining three simple ideas:
- 🧭 **Feel every movement** — a tiny vibration sensor tracks every shake and acceleration
- 📡 **Listen to radio beacons** — 3 radio towers around the city tell the drone how far away each one is
- 🧮 **Do the math** — a smart algorithm fuses all this imperfect information into an accurate position estimate

---

## 🌆 The Real-World Problem

```
        🛰️  GPS Satellite
             |
             |  Signal
             |
    🏢🏢🏢  |  🏢🏢🏢
    ████  BOUNCE ████      ← GPS signal reflects off buildings
    ████    ↗️↘️  ████         and the drone can't figure out
    ████  🚁  ████            where it actually is
    ████       ████
```

This is called the **Urban Canyon Effect**. It's a real unsolved problem that affects:
- 🚚 Drone delivery (Amazon, Wing, Zipline)
- 🚗 Self-driving cars in city centers
- 🚒 Emergency response drones
- 🏗️ Industrial inspection drones

Without GPS, most drones either **stop mid-air** or **crash**. Inertial Ghost solves this.

---

## ✅ The Solution — At a Glance

```
┌──────────────────────────────────────────────────────────────┐
│                    INERTIAL GHOST PIPELINE                    │
│                                                              │
│  Before takeoff:                                             │
│  ┌─────────────┐    ┌──────────────┐    ┌─────────────┐    │
│  │  City Map   │───▶│  A* Planner  │───▶│  Safe Route │    │
│  │ (buildings) │    │  (routing)   │    │ (waypoints) │    │
│  └─────────────┘    └──────────────┘    └─────────────┘    │
│                                                              │
│  During flight:                                              │
│  ┌───────────┐    ┌──────────────────────────────────────┐  │
│  │    IMU    │───▶│                                      │  │
│  │(feel accel│    │      ERROR-STATE KALMAN FILTER        │  │
│  │    )      │    │           (ESKF)                     │──▶ Position
│  ├───────────┤    │                                      │  │ Estimate
│  │    UWB    │───▶│   "Where am I, really?"              │  │
│  │ (3 towers │    │                                      │  │
│  │  ranging) │    └──────────────────────────────────────┘  │
│  ├───────────┤                                              │
│  │    GPS    │───▶ Only for first 4-7 seconds              │
│  └───────────┘                                              │
└──────────────────────────────────────────────────────────────┘
```

---

## 🔬 How Each Part Works

### 1. 🗺️ A* Pathfinding — Planning the Route

> *"How do I get from A to B without flying through a wall?"*

Before the drone even takes off, A* plans the entire route through the city streets.

Think of it like a smart GPS navigation app, but for a drone flying through a 3D city:

```
Start (8,8) ──────────────────────── Target (84,84)
    │                                      ▲
    │     🏢 BLOCKED  🏢 BLOCKED          │
    │                                      │
    ▼   Open street   ▶   Open street ────┘
        ↘ (diagonal)
```

**How it decides the route:**

Every possible cell in the city is scored as: **`F = G + H`**

| Symbol | Meaning | Simple version |
|--------|---------|----------------|
| `G` | Cost to reach this cell from start | "How far have I already walked?" |
| `H` | Estimated cost to reach the goal | "How far do I still need to go?" (straight line) |
| `F` | Total score | "Is this a good path or not?" |

A* always picks the cell with the **lowest F score** — it finds the absolute shortest safe path.

**Result:** A list of turns — corners where the drone needs to change direction.

---

### 2. ✂️ String-Pulling — Simplifying the Path

A* paths look like staircases (lots of diagonal steps). String-pulling smooths them out:

```
Before string-pulling:          After string-pulling:
                                
Start                           Start
  ↘                               ↘
    ↘                               ──────────▶ Corner
      ↘                                              ↘
        ↘                                              ──▶ Target
          ↓
            ↓
              ▶──▶──▶ Target

(Many small steps)              (Few smooth turns)
```

The rule: *"If I can draw a straight line between two points without hitting a building, skip everything in between."*

---

### 3. 🤖 ESKF — The Navigation Brain

> *"I have bad sensors. How do I still know where I am?"*

The **Error-State Kalman Filter** is the heart of this project. It answers one question every single frame (30 times per second):

**"Given all my imperfect sensor readings, what is my best estimate of where I am?"**

#### The Intuition

Imagine you're walking blindfolded in a room. You have two helpers:

- 🏃 **Helper A (IMU)** counts your steps and direction — very fast but gets tired and makes mistakes over time
- 📏 **Helper B (UWB)** occasionally shouts "you're 10 meters from the left wall!" — slower but more reliable

The ESKF is the **third person who listens to both helpers** and combines their information intelligently. It knows Helper A gets less reliable over time, so it trusts Helper B more as time goes on.

#### What It Tracks

```
State = [  position(x,y)  +  velocity(vx,vy)  +  bias(bx,by)  ]
             "where am I"    "how fast/which way"   "how wrong is my IMU"
```

#### Two Operations Every Frame

```
┌─────────────────────────────────────────────────────┐
│  PREDICT (every frame, using IMU)                   │
│                                                     │
│  new_position = position + velocity × time          │
│              + ½ × (acceleration - bias) × time²   │
│                                                     │
│  Uncertainty GROWS ↑ (IMU has noise)               │
└─────────────────────────────────────────────────────┘
           ↓
┌─────────────────────────────────────────────────────┐
│  UPDATE (every frame, using GPS or UWB)             │
│                                                     │
│  Innovation = what_sensor_says - what_I_predicted   │
│  Correction = Kalman_Gain × Innovation              │
│                                                     │
│  Uncertainty SHRINKS ↓ (sensor corrects drift)     │
└─────────────────────────────────────────────────────┘
```

#### Why "Error-State"?

Instead of tracking position directly, it tracks **"how wrong am I?"** — the error. The IMU computes the main movement; the filter only corrects the mistake. This is more numerically stable for fast-moving vehicles.

---

### 4. 📡 UWB Beacons — The GPS Replacement

**UWB = Ultra-Wideband** radio. Three anchors are placed around the city:

```
        UWB-C (55, 92)
            📡
           /   \
          /     \
         /  🚁   \   ← Drone measures distance to each beacon
        /         \
       /           \
    📡             📡
  UWB-A (10,50)  UWB-B (90,20)
```

Each beacon tells the drone: **"You are X meters away from me."**

Three distances from three known positions = you can calculate exactly where you are. Like GPS, but with ground-based radio towers instead of satellites.

**Noise in real measurements:**
```
True distance to UWB-A:      47.00 m
Measured distance:            47.18 m  ← 0.18m noise (radio interference)
```

The ESKF handles this noise — it knows the measurement is imperfect and weights it accordingly.

---

### 5. 🏃 IMU — Feeling Every Movement

The **Inertial Measurement Unit** measures acceleration every frame. In our simulation, we generate realistic synthetic IMU data:

```
True acceleration:   [1.2, 0.8] m/s²
MEMS noise added:  + [0.05, -0.03] m/s²   (sensor noise)
Bias drift added:  + [0.02, 0.01] m/s²    (slow drift over time)
                   ─────────────────
IMU reads:           [1.27, 0.78] m/s²
```

If you only use IMU (no corrections), the error grows **quadratically** — position error after 30 seconds can be **tens of meters**.

---

## 🎮 The 3D Simulation (Godot 4)

The entire navigation system is visualised in a real-time 3D simulation built in **Godot 4.6**.

### What You See

```
┌─────────────────────────────────────────────────────────────┐
│  INERTIAL GHOST                    ┌───────────────────┐    │
│  Frame: 450 / 900                  │   2D MAP (top)    │    │
│  Mode: GHOST MODE (GPS DENIED) 🔴  │                   │    │
│  GPS Signal:  0.00                 │  🟦 Buildings     │    │
│  EKF Conf:    0.88                 │  🟢 Ghost trail   │    │
│  VIO Features: 328                 │  🔵 GPS trail     │    │
│  IMU Drift:   53.3 m               │  🟡 Target ●      │    │
│  Altitude:    25.0 m               └───────────────────┘    │
│  Speed:       5.1 m/s [1.0×]                                │
│                                                             │
│         🏢     🏢          🏢🏢                             │
│              🚁  ←drone                                     │
│    🏢              🏢           🏢                          │
│              🏢        🏢                                    │
│  🔵━━━━━━━━━━🟢🟢🟢🟢  ← trails                           │
│                                                             │
│  CONTROLS                                                   │
│  SPACE  Play / Pause                                        │
│  R      Reset                                               │
│  F      Follow drone                                        │
│  O      Orbit view                                          │
│  N / B  Step fwd / back                                     │
│  +/-    Sim speed                                           │
└─────────────────────────────────────────────────────────────┘
```

### The Three Trails Explained

| Trail | Color | What it shows |
|-------|-------|--------------|
| **GPS Trail** | 🔵 Blue | First 4–7 seconds. ESKF + GPS fusion. Near-perfect accuracy. |
| **Ghost Trail** | 🟢 Green | After GPS loss. ESKF + UWB + IMU only. Slight drift, still accurate. |
| **IMU Trail** | 🟠 Orange | What happens with **no filter** — dead reckoning. Crashes into wall. |

The difference between the orange trail and the green trail **is the entire point of this project.**

### The 4 Flight Phases

```
Altitude
(meters)
  25m │          ┌──────────────────────────────┐
      │         /│  CRUISE (A* path, ESKF active)│\
      │        / │                              │  \
      │       /  │                              │   \
   0m │──────/   │                              │    \──────
      │ TAKEOFF  │ GPS ALIVE │ GPS DENIED ──────│  LANDING
      └──────────┴───────────┴──────────────────┴──────────▶ Time
      Frame: 0   60         ~180                840       900
```

---

## 📊 Algorithms Used

| Algorithm | Purpose | Used In |
|-----------|---------|---------|
| **A\*** | Shortest collision-free path through city | `demo_simulator.py` |
| **ESKF** | Fuse IMU + UWB into position estimate | `demo_simulator.py` |
| **String-Pulling** | Smooth staircase A\* path into clean turns | `demo_simulator.py` |
| **Arc-Length Interpolation** | Constant-speed motion along path | `demo_simulator.py` |
| **Dead Reckoning** | IMU-only fallback (the failure case) | `demo_simulator.py` |
| **Linear Interpolation (Lerp)** | Sub-frame smooth playback in Godot | `Main.gd` |

---

## 🔗 How Python Connects to Godot

```
Python (demo_simulator.py)            Godot (Main.gd)
─────────────────────────             ──────────────────────
 Run A* pathfinder                      At startup:
 Run ESKF simulation         ──────▶   OS.execute("python demo_simulator.py")
 Write scenario.json                    
                                        Read scenario.json
                             ──────▶   Build 3D buildings from data
                                        Follow drone_path[] each frame
                                        Draw trails, update HUD
```

Godot doesn't run the navigation algorithms itself — Python pre-computes everything and saves it to `scenario.json`. Godot is the **player** that visualises the pre-computed mission.

**Why this design?**
- Godot can scrub forward/backward in time (like a video player)
- Speed control works (0.25× to 8× playback)
- No network required — runs fully offline

---

## 🚀 Quick Start

### Prerequisites

- [Python 3.10+](https://python.org)
- [Godot 4.6.3](https://godotengine.org/download)
- NumPy (`pip install numpy`)

### Run the Simulation

```bash
# 1. Clone the repository
git clone https://github.com/Sankalp895/inertial-ghost.git
cd inertial-ghost

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Generate a scenario (optional — Godot does this automatically)
python showcase/demo_simulator.py --generate-only

# 4. Open in Godot
#    File → Open Project → select godot_sim/project.godot
#    Press F5 to run
```

### Keyboard Controls (in simulation)

| Key | Action |
|-----|--------|
| `SPACE` | Play / Pause |
| `R` | Reset to beginning |
| `F` | Follow drone (camera tracks drone) |
| `O` | Orbit view (camera circles the city) |
| `N` / `B` | Step one frame forward / back |
| `+` / `-` | Speed up / slow down playback |

---

## 📁 Project Structure

```
inertial-ghost/
│
├── godot_sim/                  # Godot 4 3D visualisation
│   ├── scenes/Main.tscn        # Main scene
│   ├── scripts/Main.gd         # All simulation logic
│   └── project.godot           # Project config
│
├── showcase/
│   └── demo_simulator.py       # Complete navigation pipeline
│       ├── A* pathfinder
│       ├── ESKF implementation
│       ├── Synthetic IMU generator
│       ├── UWB range simulator
│       └── Scenario JSON writer
│
├── src/                        # Core algorithm modules
├── data/                       # Simulation output data
├── requirements.txt
└── README.md
```

---

## 🧠 Key Concepts Summarised

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  GPS works     →  Drone knows exactly where it is  ✅      │
│                                                             │
│  GPS fails     →  IMU only → drifts → crashes      ❌      │
│                                                             │
│  GPS fails     →  IMU + UWB + ESKF → stays on path ✅      │
│                                                             │
│  The difference between ❌ and ✅ is Inertial Ghost.        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 🌍 Real-World Applications

| Application | Why GPS-denied navigation matters |
|-------------|----------------------------------|
| 🚚 **Urban Drone Delivery** | Tall buildings block GPS in dense cities |
| 🏭 **Warehouse Robots** | No GPS indoors at all |
| 🚒 **Search & Rescue** | Forests, collapsed buildings, tunnels |
| 🪖 **Defense** | GPS jamming is a real battlefield threat |
| 🚗 **Autonomous Cars** | Tunnels, parking garages, urban canyons |

---

## 📚 Algorithms & References

- **A\* Search Algorithm** — Hart, Nilsson, Raphael (1968)
- **Kalman Filter** — Rudolf Kálmán (1960)
- **Error-State Kalman Filter** — Joan Solà, *"A micro Lie theory for state estimation in robotics"* (2018)
- **UWB Positioning** — IEEE 802.15.4a standard

---

## 👨‍💻 Author

**Sankalp** — Built as a showcase of GPS-denied autonomous navigation concepts using real sensor fusion mathematics, implemented from scratch in Python with a full 3D visualisation in Godot 4.

---

<div align="center">

*If the orange trail is where drones go without this system,*
*the green trail is where Inertial Ghost takes them.*

**⭐ Star this repo if you found it interesting**

</div>
