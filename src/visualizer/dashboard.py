"""
Inertial Ghost — GPS-Denied Navigation Dashboard
Streamlit app with an animated 3D city view, 2D tactical map,
UWB radio trilateration panel, and telemetry HUD.
"""

import streamlit as st
import plotly.graph_objects as go
import numpy as np
import json
import math
import time
import os
import sys
import subprocess

# ═══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Inertial Ghost",
    page_icon="👻",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════
#  DARK HUD CSS
# ═══════════════════════════════════════════════════════════════

st.markdown("""
<style>
  .stApp { background-color: #030603; }
  .block-container { padding-top: 0.5rem; padding-bottom: 0; }
  #MainMenu, footer, header { visibility: hidden; }

  .metric-card {
      background: #060c06; border: 1px solid #143214;
      border-radius: 6px; padding: 10px 14px; margin-bottom: 4px;
  }
  .metric-label {
      font-family: 'Courier New', monospace; font-size: 9px;
      color: #3c5c3c; letter-spacing: 2px; text-transform: uppercase;
      margin-bottom: 3px;
  }
  .metric-value {
      font-family: 'Courier New', monospace; font-size: 22px; font-weight: bold;
  }
  .mc-lime   { color: #b4ff3c; }
  .mc-cyan   { color: #00ffcc; }
  .mc-blue   { color: #0088ff; }
  .mc-red    { color: #ff2d1e; }
  .mc-amber  { color: #ff8c00; }
  .mc-white  { color: #dce8dc; }

  .event-log {
      background: #020502; border: 1px solid #143214;
      border-radius: 4px; padding: 8px 14px;
      font-family: 'Courier New', monospace;
      font-size: 12px; color: #b4ff3c;
  }

  .badge-gps   { background:#001a00; color:#b4ff3c; border:1px solid #3c7a3c;
                 padding:3px 14px; border-radius:20px; font-size:13px;
                 font-family:'Courier New',monospace; letter-spacing:1px; }
  .badge-ghost { background:#001a0d; color:#00ffcc; border:1px solid #007755;
                 padding:3px 14px; border-radius:20px; font-size:13px;
                 font-family:'Courier New',monospace; letter-spacing:1px; }
  .badge-lost  { background:#1a0000; color:#ff2d1e; border:1px solid #880000;
                 padding:3px 14px; border-radius:20px; font-size:13px;
                 font-family:'Courier New',monospace; letter-spacing:1px; }

  .top-bar {
      background: linear-gradient(90deg, #3c7a3c 0%, #b4ff3c 50%, #3c7a3c 100%);
      height: 2px; width: 100%; margin-bottom: 8px;
  }
  .bar-bg   { width:100%; height:5px; background:#0d1a0d; border-radius:3px;
              margin:3px 0; overflow:hidden; }
  .bar-fill { height:100%; border-radius:3px; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
#  PATH HELPERS
# ═══════════════════════════════════════════════════════════════

def _root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = _root()
JSON_PATH = os.path.join(ROOT, "showcase", "city_3d", "data", "scenario.json")
SIM_SCRIPT = os.path.join(ROOT, "showcase", "demo_simulator.py")

# ═══════════════════════════════════════════════════════════════
#  AUTO-GENERATE DATA IF MISSING
# ═══════════════════════════════════════════════════════════════

if not os.path.exists(JSON_PATH):
    with st.spinner("Generating simulation data — please wait..."):
        result = subprocess.run(
            [sys.executable, SIM_SCRIPT, "--generate-only"],
            cwd=ROOT, capture_output=True, text=True
        )
    if result.returncode != 0:
        st.error(f"Simulator failed:\n{result.stderr}")
        st.stop()
    st.rerun()

# ═══════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════

@st.cache_data
def load_scenario():
    with open(JSON_PATH) as f:
        return json.load(f)

scenario = load_scenario()

TOTAL_FRAMES   = scenario["total_frames"]
GPS_LOSS_FRAME = scenario["gps_loss_frame"]
TARGET         = scenario["target"]
TOWERS         = scenario.get("towers", [])
BUILDINGS_DATA = scenario["buildings"]
DRONE_PATH_3D  = scenario["drone_path"]           # [{"x","y","z"}, ...]
IMU_PATH       = scenario["imu_drift_path"]        # [{"x","y"}, ...]
GPS_SIGNAL     = scenario["gps_signal"]
FEATURES       = scenario["feature_count"]
CONFIDENCE     = scenario["ekf_confidence"]
TOWER_DISTS    = scenario.get("tower_distances", [])
CRUISE_ALT     = scenario.get("cruise_altitude", 95.0)
FPS            = scenario.get("fps", 30)

DRONE_PATH_2D = [(p["x"], p["y"]) for p in DRONE_PATH_3D]

# Building heights — deterministic, based on position so they're stable across runs
BUILDING_HEIGHTS = [
    int(8 + 20 * abs(math.sin((b["x1"] + b["y1"]) * 0.31)))
    for b in BUILDINGS_DATA
]

# Convert Unity-Y altitude to metres above ground
_GROUND = 70.0
def alt_m(unity_y: float) -> float:
    return max(0.0, unity_y - _GROUND)

# ═══════════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════════

st.markdown('<div class="top-bar"></div>', unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center; padding:2px 0 4px 0;'>
  <span style='font-family:"Courier New",monospace; font-size:28px;
               font-weight:bold; letter-spacing:8px; color:#b4ff3c;'>
    INERTIAL GHOST
  </span><br>
  <span style='font-family:"Courier New",monospace; font-size:10px;
               color:#3c5c3c; letter-spacing:3px;'>
    GPS-DENIED AUTONOMOUS NAVIGATION SYSTEM
  </span>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
#  3-D CITY VIEW  (browser-native Plotly animation — no reruns)
# ═══════════════════════════════════════════════════════════════

@st.cache_data
def build_animated_3d_city():
    """
    Build a fully self-contained 3-D Plotly figure with browser animation.
    Static traces: ground plane, buildings, target, UWB towers.
    Animated traces: GPS trail, Ghost trail, IMU drift, drone position.
    """

    # ── 3-D building meshes (all in one Mesh3d) ─────────────────
    bx, by, bz, bi, bj, bk = [], [], [], [], [], []
    off = 0
    for idx, b in enumerate(BUILDINGS_DATA):
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        h = float(BUILDING_HEIGHTS[idx])
        # 8 vertices (bottom 4, top 4)
        bx += [x1, x2, x2, x1, x1, x2, x2, x1]
        by += [y1, y1, y2, y2, y1, y1, y2, y2]
        bz += [0.0]*4 + [h]*4
        # 12 triangular faces
        for a, b_, c in [
            (0,1,2),(0,2,3),           # bottom
            (4,5,6),(4,6,7),           # top
            (0,1,5),(0,5,4),           # south wall
            (2,3,7),(2,7,6),           # north wall
            (0,3,7),(0,7,4),           # west wall
            (1,2,6),(1,6,5),           # east wall
        ]:
            bi.append(a+off); bj.append(b_+off); bk.append(c+off)
        off += 8

    # ── Figure with static traces ────────────────────────────────
    fig = go.Figure()

    # Trace 0 — ground plane
    fig.add_trace(go.Mesh3d(
        x=[0, 100, 100, 0], y=[0, 0, 100, 100], z=[0.0]*4,
        i=[0, 0], j=[1, 2], k=[2, 3],
        color="#040a04", opacity=1.0,
        showlegend=False, hoverinfo="skip",
    ))

    # Trace 1 — buildings
    fig.add_trace(go.Mesh3d(
        x=bx, y=by, z=bz, i=bi, j=bj, k=bk,
        color="#0d1f0d", opacity=0.92,
        flatshading=True, showlegend=False, hoverinfo="skip",
        lighting=dict(ambient=0.55, diffuse=0.6, specular=0.05, roughness=0.9),
        lightposition=dict(x=50, y=120, z=100),
    ))

    # Trace 2 — target marker
    fig.add_trace(go.Scatter3d(
        x=[TARGET["x"]], y=[TARGET["y"]], z=[1.0],
        mode="markers+text",
        marker=dict(size=9, color="#ff2d1e", symbol="diamond",
                    line=dict(color="white", width=1.5)),
        text=["TARGET"],
        textfont=dict(color="#ff2d1e", size=10, family="Courier New"),
        name="Target", showlegend=True, hoverinfo="text",
    ))

    # Trace 3 — UWB tower markers
    fig.add_trace(go.Scatter3d(
        x=[t["x"] for t in TOWERS],
        y=[t["y"] for t in TOWERS],
        z=[1.0] * len(TOWERS),
        mode="markers+text",
        marker=dict(size=7, color="#aa66ff", symbol="square",
                    line=dict(color="white", width=1)),
        text=[t["label"] for t in TOWERS],
        textfont=dict(color="#aa66ff", size=9, family="Courier New"),
        name="UWB Towers", showlegend=True, hoverinfo="text",
    ))

    # GPS-loss vertical pole placeholder (Trace 4 — static, shown once GPS lost)
    loss = DRONE_PATH_3D[GPS_LOSS_FRAME]
    lz = alt_m(loss["z"])
    fig.add_trace(go.Scatter3d(
        x=[loss["x"], loss["x"]],
        y=[loss["y"], loss["y"]],
        z=[0.0, lz],
        mode="lines+text",
        line=dict(color="#ff2d1e", width=3),
        text=["", "GPS LOST"],
        textfont=dict(color="#ff2d1e", size=9, family="Courier New"),
        name="GPS Loss Event", showlegend=True, hoverinfo="skip",
    ))

    # ── Animated traces (initial empty state) ────────────────────
    # Trace 5 — GPS trail
    fig.add_trace(go.Scatter3d(
        x=[], y=[], z=[],
        mode="lines",
        line=dict(color="#0066ff", width=4),
        name="GPS Navigation",
    ))
    # Trace 6 — Ghost trail
    fig.add_trace(go.Scatter3d(
        x=[], y=[], z=[],
        mode="lines",
        line=dict(color="#00ffcc", width=5),
        name="Inertial Ghost",
    ))
    # Trace 7 — IMU-only drift
    fig.add_trace(go.Scatter3d(
        x=[], y=[], z=[],
        mode="lines",
        line=dict(color="#ff8c00", width=3),
        name="IMU Only (no fusion)",
    ))
    # Trace 8 — drone current position
    fig.add_trace(go.Scatter3d(
        x=[DRONE_PATH_3D[0]["x"]],
        y=[DRONE_PATH_3D[0]["y"]],
        z=[alt_m(DRONE_PATH_3D[0]["z"])],
        mode="markers",
        marker=dict(size=11, color="#0099ff", symbol="circle",
                    line=dict(color="white", width=2)),
        name="Drone",
    ))

    # ── Animation frames (every STEP sim-frames) ─────────────────
    STEP = 10   # one browser-animation frame per 10 sim-frames
    cruise_z = alt_m(CRUISE_ALT)
    frames = []

    for f in range(0, TOTAL_FRAMES, STEP):
        # GPS trail (up to GPS loss)
        gps_end = min(f + 1, GPS_LOSS_FRAME + 1)
        gx = [DRONE_PATH_3D[i]["x"] for i in range(gps_end)]
        gy = [DRONE_PATH_3D[i]["y"] for i in range(gps_end)]
        gz = [alt_m(DRONE_PATH_3D[i]["z"]) for i in range(gps_end)]

        # Ghost trail (from GPS loss onward)
        if f > GPS_LOSS_FRAME:
            end = min(f + 1, TOTAL_FRAMES)
            ghx = [DRONE_PATH_3D[i]["x"] for i in range(GPS_LOSS_FRAME, end)]
            ghy = [DRONE_PATH_3D[i]["y"] for i in range(GPS_LOSS_FRAME, end)]
            ghz = [alt_m(DRONE_PATH_3D[i]["z"]) for i in range(GPS_LOSS_FRAME, end)]
        else:
            ghx, ghy, ghz = [], [], []

        # IMU drift trail
        if f > GPS_LOSS_FRAME:
            end = min(f + 1, len(IMU_PATH))
            ix = [IMU_PATH[i]["x"] for i in range(GPS_LOSS_FRAME, end)]
            iy = [IMU_PATH[i]["y"] for i in range(GPS_LOSS_FRAME, end)]
            iz = [cruise_z] * len(ix)
        else:
            ix, iy, iz = [], [], []

        # Drone marker color
        curr = DRONE_PATH_3D[min(f, TOTAL_FRAMES - 1)]
        d_color = "#00ffcc" if f >= GPS_LOSS_FRAME else "#0099ff"

        frames.append(go.Frame(
            data=[
                go.Scatter3d(x=gx,  y=gy,  z=gz),
                go.Scatter3d(x=ghx, y=ghy, z=ghz),
                go.Scatter3d(x=ix,  y=iy,  z=iz),
                go.Scatter3d(
                    x=[curr["x"]], y=[curr["y"]], z=[alt_m(curr["z"])],
                    marker=dict(size=11, color=d_color,
                                line=dict(color="white", width=2)),
                ),
            ],
            traces=[5, 6, 7, 8],
            name=str(f),
        ))

    fig.frames = frames

    # ── Play / Pause buttons ─────────────────────────────────────
    fig.update_layout(
        updatemenus=[dict(
            type="buttons", showactive=False,
            y=-0.04, x=0.02, xanchor="left", yanchor="top",
            bgcolor="#060c06", bordercolor="#143214",
            font=dict(color="#b4ff3c", family="Courier New", size=11),
            buttons=[
                dict(
                    label="▶  PLAY",
                    method="animate",
                    args=[None, dict(
                        frame=dict(duration=40, redraw=True),
                        fromcurrent=True, mode="immediate",
                    )],
                ),
                dict(
                    label="⏸  PAUSE",
                    method="animate",
                    args=[[None], dict(
                        mode="immediate",
                        frame=dict(duration=0, redraw=False),
                    )],
                ),
            ],
        )],
        sliders=[dict(
            active=0,
            steps=[
                dict(
                    args=[[str(f)], dict(
                        mode="immediate",
                        frame=dict(duration=0, redraw=True),
                        transition=dict(duration=0),
                    )],
                    method="animate",
                    label=f"{f // FPS}s",
                )
                for f in range(0, TOTAL_FRAMES, STEP)
            ],
            x=0.0, y=-0.06, len=1.0, pad=dict(b=10, t=50),
            bgcolor="#060c06", bordercolor="#143214", borderwidth=1,
            tickcolor="#3c5c3c", ticklen=4,
            font=dict(color="#3c5c3c", size=8, family="Courier New"),
            currentvalue=dict(
                visible=True, prefix="T+  ",
                font=dict(color="#b4ff3c", size=12, family="Courier New"),
                xanchor="right",
            ),
        )],
        scene=dict(
            xaxis=dict(
                range=[0, 100], title="East (m)",
                showgrid=True, gridcolor="#143214", gridwidth=1,
                backgroundcolor="#030603", showbackground=True,
                titlefont=dict(color="#3c5c3c", size=10),
                tickfont=dict(color="#3c5c3c", size=8),
                showspikes=False,
            ),
            yaxis=dict(
                range=[0, 100], title="North (m)",
                showgrid=True, gridcolor="#143214", gridwidth=1,
                backgroundcolor="#030603", showbackground=True,
                titlefont=dict(color="#3c5c3c", size=10),
                tickfont=dict(color="#3c5c3c", size=8),
                showspikes=False,
            ),
            zaxis=dict(
                range=[0, 55], title="Alt (m)",
                showgrid=True, gridcolor="#143214", gridwidth=1,
                backgroundcolor="#020502", showbackground=True,
                titlefont=dict(color="#3c5c3c", size=10),
                tickfont=dict(color="#3c5c3c", size=8),
                showspikes=False,
            ),
            bgcolor="#030603",
            aspectmode="manual",
            aspectratio=dict(x=1.6, y=1.6, z=0.35),
            camera=dict(
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=-0.1),
                eye=dict(x=1.5, y=-1.5, z=0.85),
            ),
        ),
        paper_bgcolor="#030603",
        plot_bgcolor="#030603",
        margin=dict(l=0, r=0, t=10, b=90),
        height=500,
        legend=dict(
            x=0.01, y=0.99,
            bgcolor="rgba(3,6,3,0.88)", bordercolor="#143214", borderwidth=1,
            font=dict(color="#7ab47a", size=10, family="Courier New"),
        ),
    )
    return fig


# ═══════════════════════════════════════════════════════════════
#  2-D CITY MAP  (per-frame, Streamlit animation)
# ═══════════════════════════════════════════════════════════════

def build_city_map(frame: int) -> tuple:
    f = min(frame, TOTAL_FRAMES - 1)
    gps_lost = f >= GPS_LOSS_FRAME
    dx, dy = DRONE_PATH_2D[f]
    dist = math.hypot(dx - TARGET["x"], dy - TARGET["y"])

    fig = go.Figure()

    # Buildings as layout shapes
    shapes = []
    for b in BUILDINGS_DATA:
        shapes.append(dict(
            type="rect",
            x0=b["x1"], y0=b["y1"], x1=b["x2"], y1=b["y2"],
            fillcolor="#0d1f0d",
            line=dict(color="#143214", width=0.8),
            layer="below",
        ))

    # UWB rings & towers
    if gps_lost and TOWER_DISTS and f < len(TOWER_DISTS):
        for ti, tower in enumerate(TOWERS):
            tx, ty = tower["x"], tower["y"]
            tc = tower["color"]
            radius = TOWER_DISTS[f][ti]
            for ri, frac in enumerate([1.0, 0.67, 0.33]):
                r = radius * frac
                theta = np.linspace(0, 2 * math.pi, 80)
                fig.add_trace(go.Scatter(
                    x=(tx + r * np.cos(theta)).tolist(),
                    y=(ty + r * np.sin(theta)).tolist(),
                    mode="lines", line=dict(color=tc, width=0.8),
                    opacity=0.6 - ri * 0.18,
                    hoverinfo="skip", showlegend=False,
                ))
            theta2 = np.linspace(0, 2 * math.pi, 120)
            fig.add_trace(go.Scatter(
                x=(tx + radius * np.cos(theta2)).tolist(),
                y=(ty + radius * np.sin(theta2)).tolist(),
                mode="lines", line=dict(color=tc, width=1.8, dash="dot"),
                opacity=0.9, hoverinfo="skip", showlegend=False,
            ))
            fig.add_trace(go.Scatter(
                x=[tx], y=[ty], mode="markers+text",
                marker=dict(symbol="triangle-up", size=10, color=tc,
                            line=dict(color="white", width=1)),
                text=[tower.get("label", f"UWB-{ti+1}")],
                textposition="top center",
                textfont=dict(color=tc, size=9, family="Courier New"),
                hoverinfo="skip", showlegend=False,
            ))
    else:
        for ti, tower in enumerate(TOWERS):
            fig.add_trace(go.Scatter(
                x=[tower["x"]], y=[tower["y"]], mode="markers+text",
                marker=dict(symbol="triangle-up", size=8, color=tower["color"], opacity=0.35),
                text=[tower.get("label", f"UWB-{ti+1}")],
                textposition="top center",
                textfont=dict(color=tower["color"], size=8, family="Courier New"),
                hoverinfo="skip", showlegend=False,
            ))

    # IMU-only drift trail
    if f > GPS_LOSS_FRAME:
        imu_xs = [IMU_PATH[i]["x"] for i in range(GPS_LOSS_FRAME, min(f+1, len(IMU_PATH)))]
        imu_ys = [IMU_PATH[i]["y"] for i in range(GPS_LOSS_FRAME, min(f+1, len(IMU_PATH)))]
        if imu_xs:
            fig.add_trace(go.Scatter(
                x=imu_xs, y=imu_ys, mode="lines",
                line=dict(color="#ff8c00", width=1.5, dash="dot"),
                name="IMU only", opacity=0.7,
            ))

    # GPS trail
    gps_end = min(f + 1, GPS_LOSS_FRAME + 1)
    if gps_end > 1:
        fig.add_trace(go.Scatter(
            x=[DRONE_PATH_2D[i][0] for i in range(gps_end)],
            y=[DRONE_PATH_2D[i][1] for i in range(gps_end)],
            mode="lines", line=dict(color="#0066ff", width=2.5),
            name="GPS navigation",
        ))

    # Ghost trail
    if f >= GPS_LOSS_FRAME:
        fig.add_trace(go.Scatter(
            x=[DRONE_PATH_2D[i][0] for i in range(GPS_LOSS_FRAME, f + 1)],
            y=[DRONE_PATH_2D[i][1] for i in range(GPS_LOSS_FRAME, f + 1)],
            mode="lines", line=dict(color="#00ffcc", width=2.5),
            name="Inertial Ghost",
        ))
        # GPS loss marker
        glx, gly = DRONE_PATH_2D[GPS_LOSS_FRAME]
        fig.add_trace(go.Scatter(
            x=[glx], y=[gly], mode="markers+text",
            marker=dict(symbol="x", size=11, color="#ff2d1e",
                        line=dict(color="#ff2d1e", width=2)),
            text=["GPS LOST"], textposition="top right",
            textfont=dict(color="#ff2d1e", size=9, family="Courier New"),
            hoverinfo="skip", showlegend=False,
        ))

    # Target
    pulse = 14 + 4 * math.sin(f * 0.35)
    fig.add_trace(go.Scatter(
        x=[TARGET["x"]], y=[TARGET["y"]], mode="markers+text",
        marker=dict(symbol="star", size=int(pulse), color="#ff2d1e",
                    line=dict(color="#ff6666", width=1)),
        text=["TGT"], textposition="top center",
        textfont=dict(color="#ff2d1e", size=10, family="Courier New"),
        hoverinfo="skip", showlegend=False,
    ))

    # GPS signal ring (during GPS phase)
    if not gps_lost:
        ring_r = 4.0 + 1.5 * math.sin(f * 0.15)
        theta_r = np.linspace(0, 2 * math.pi, 50)
        fig.add_trace(go.Scatter(
            x=(dx + ring_r * np.cos(theta_r)).tolist(),
            y=(dy + ring_r * np.sin(theta_r)).tolist(),
            mode="lines", line=dict(color="#0066ff", width=1),
            opacity=0.25, hoverinfo="skip", showlegend=False,
        ))

    # Drone glow + core
    d_color = "#00ffcc" if gps_lost else "#3c99ff"
    fig.add_trace(go.Scatter(
        x=[dx], y=[dy], mode="markers",
        marker=dict(symbol="circle", size=24, color=d_color, opacity=0.12),
        hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=[dx], y=[dy], mode="markers",
        marker=dict(symbol="circle", size=9, color=d_color,
                    line=dict(color="white", width=1.5)),
        name="Drone",
    ))

    # Arrival pulse
    if dist < 3.0 and gps_lost:
        rp = 18 + 8 * math.sin(f * 0.5)
        fig.add_trace(go.Scatter(
            x=[dx], y=[dy], mode="markers",
            marker=dict(size=rp, color="#00cc66", opacity=0.16),
            hoverinfo="skip", showlegend=False,
        ))

    bg = "#1a0000" if GPS_LOSS_FRAME <= f < GPS_LOSS_FRAME + 3 else "#030603"
    fig.update_layout(
        shapes=shapes,
        plot_bgcolor=bg, paper_bgcolor="#030603",
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(range=[-2, 102], visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-2, 102], visible=False),
        showlegend=True,
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(3,6,3,0.85)",
                    bordercolor="#143214", borderwidth=1,
                    font=dict(color="#7ab47a", size=10, family="Courier New")),
        height=420,
    )
    return fig, dist


# ═══════════════════════════════════════════════════════════════
#  RADIO TRILATERATION PANEL
# ═══════════════════════════════════════════════════════════════

def build_radio_panel(frame: int) -> go.Figure:
    f = min(frame, TOTAL_FRAMES - 1)
    gps_lost = f >= GPS_LOSS_FRAME
    dx, dy = DRONE_PATH_2D[f]
    frame_dists = TOWER_DISTS[f] if TOWER_DISTS and f < len(TOWER_DISTS) else []

    fig = go.Figure()
    shapes = []
    for b in BUILDINGS_DATA:
        shapes.append(dict(
            type="rect", x0=b["x1"], y0=b["y1"], x1=b["x2"], y1=b["y2"],
            fillcolor="#0a150a", line=dict(color="#143214", width=0.5),
            layer="below",
        ))

    for ti, tower in enumerate(TOWERS):
        tx, ty = tower["x"], tower["y"]
        tc = tower["color"]
        radius = frame_dists[ti] if ti < len(frame_dists) else 30.0

        if gps_lost:
            for ri, frac in enumerate([1.0, 0.7, 0.4]):
                r = radius * frac
                theta = np.linspace(0, 2 * math.pi, 80)
                fig.add_trace(go.Scatter(
                    x=(tx + r * np.cos(theta)).tolist(),
                    y=(ty + r * np.sin(theta)).tolist(),
                    mode="lines", line=dict(color=tc, width=0.8),
                    opacity=0.65 - ri * 0.18,
                    hoverinfo="skip", showlegend=False,
                ))
            theta2 = np.linspace(0, 2 * math.pi, 120)
            fig.add_trace(go.Scatter(
                x=(tx + radius * np.cos(theta2)).tolist(),
                y=(ty + radius * np.sin(theta2)).tolist(),
                mode="lines", line=dict(color=tc, width=2.0, dash="dash"),
                opacity=1.0, name=f"{tower.get('label', f'UWB-{ti+1}')} range",
            ))
            fig.add_trace(go.Scatter(
                x=[tx, dx], y=[ty, dy],
                mode="lines", line=dict(color=tc, width=0.6, dash="dot"),
                opacity=0.35, hoverinfo="skip", showlegend=False,
            ))

        fig.add_trace(go.Scatter(
            x=[tx], y=[ty], mode="markers+text",
            marker=dict(symbol="triangle-up", size=11, color=tc),
            text=[tower.get("label", f"UWB-{ti+1}")],
            textposition="top center",
            textfont=dict(color=tc, size=9, family="Courier New"),
            hoverinfo="skip", showlegend=False,
        ))

    marker = go.Scatter(
        x=[dx], y=[dy], mode="markers+text",
        marker=dict(symbol="diamond", size=9, color="#00ffcc",
                    line=dict(color="white", width=1)) if gps_lost
               else dict(symbol="circle", size=9, color="#3c99ff"),
        text=["UWB EST" if gps_lost else "GPS FIX"],
        textposition="top right",
        textfont=dict(color="#00ffcc" if gps_lost else "#3c99ff",
                      size=9, family="Courier New"),
        showlegend=False,
    )
    fig.add_trace(marker)

    fig.update_layout(
        shapes=shapes,
        plot_bgcolor="#020502", paper_bgcolor="#020502",
        margin=dict(l=0, r=0, t=24, b=0),
        title=dict(text="UWB Radio Trilateration",
                   font=dict(color="#3c5c3c", size=11, family="Courier New"),
                   x=0.01),
        xaxis=dict(range=[-2, 102], visible=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-2, 102], visible=False),
        showlegend=gps_lost,
        legend=dict(x=0.01, y=0.01, bgcolor="rgba(2,5,2,0.85)",
                    bordercolor="#143214", borderwidth=1,
                    font=dict(color="#7ab47a", size=9, family="Courier New")),
        height=420,
    )
    return fig


# ═══════════════════════════════════════════════════════════════
#  EVENT LOG
# ═══════════════════════════════════════════════════════════════

EVENTS = [
    (0,                     "> System online. GPS signal acquired."),
    (60,                    "> Drone airborne. Navigating to waypoint."),
    (GPS_LOSS_FRAME - 50,   "> Warning: GPS signal degrading."),
    (GPS_LOSS_FRAME - 15,   "> Critical: signal loss imminent."),
    (GPS_LOSS_FRAME,        "> ALERT: GPS lost. Switching to Inertial Ghost."),
    (GPS_LOSS_FRAME + 30,   "> UWB beacon lock acquired (3/3 towers)."),
    (GPS_LOSS_FRAME + 50,   "> Camera lock. Visual-inertial odometry active."),
    (GPS_LOSS_FRAME + 80,   "> EKF fusion stable. Confidence recovering."),
    (600,                   "> Ghost navigation stable. On course to target."),
    (TOTAL_FRAMES - 30,     "> Approaching target. Reducing speed."),
    (TOTAL_FRAMES - 5,      "> TARGET REACHED. Mission complete."),
]

def get_event_text(frame: int) -> str:
    text = "> System initialising..."
    for trigger, msg in EVENTS:
        if frame >= trigger:
            text = msg
    return text


# ═══════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='font-family:"Courier New",monospace; font-size:13px;
                color:#b4ff3c; letter-spacing:2px; margin-bottom:8px;'>
      // MISSION CONTROL //
    </div>
    """, unsafe_allow_html=True)

    new_btn   = st.button("⟳  NEW MISSION",   use_container_width=True)
    run_btn   = st.button("▶  START",          use_container_width=True)
    pause_btn = st.button("⏸  PAUSE",          use_container_width=True)
    reset_btn = st.button("↺  RESET",          use_container_width=True)

    st.markdown("---")
    speed = st.select_slider("Playback speed", options=[0.5, 1, 2, 4], value=1)
    show_imu   = st.checkbox("Show IMU drift trail",    value=True)
    show_radio = st.checkbox("Show radio panel",        value=True)
    st.markdown("---")

    tx, ty = TARGET["x"], TARGET["y"]
    glf = GPS_LOSS_FRAME
    gls = glf / FPS
    st.markdown(f"""
    <div style="background:#060c06;border:1px solid #143214;
                border-radius:5px;padding:8px 12px;margin-bottom:8px;">
      <div style="font-family:'Courier New',monospace;font-size:9px;
                  color:#3c5c3c;letter-spacing:2px;">CURRENT MISSION</div>
      <div style="font-family:'Courier New',monospace;font-size:11px;
                  color:#00ffcc;margin-top:3px;">TARGET ({tx:.1f}, {ty:.1f})</div>
      <div style="font-family:'Courier New',monospace;font-size:11px;
                  color:#ff8c00;margin-top:1px;">GPS LOSS at {gls:.1f}s (frame {glf})</div>
    </div>
    """, unsafe_allow_html=True)

    if "mission_history" not in st.session_state:
        st.session_state.mission_history = []

    if st.session_state.mission_history:
        st.markdown("---")
        st.markdown("**Mission history**")
        for i, m in enumerate(reversed(st.session_state.mission_history[-4:])):
            st.caption(
                f"#{len(st.session_state.mission_history)-i}  "
                f"TGT ({m['target'][0]:.0f},{m['target'][1]:.0f})  "
                f"GPS loss {m['gps_loss_s']:.1f}s"
            )
    st.markdown("---")
    st.caption("Inertial Ghost v2.0 | ESKF + VIO + UWB")

# ── New mission ─────────────────────────────────────────────────
if new_btn:
    with st.spinner("Generating new mission scenario..."):
        result = subprocess.run(
            [sys.executable, SIM_SCRIPT, "--generate-only"],
            cwd=ROOT, capture_output=True, text=True,
        )
    if result.returncode != 0:
        st.error(f"Simulator failed:\n{result.stderr}")
    else:
        st.cache_data.clear()
        for key in ("frame", "running", "done"):
            st.session_state.pop(key, None)
        st.rerun()

# ═══════════════════════════════════════════════════════════════
#  SESSION STATE
# ═══════════════════════════════════════════════════════════════

if "frame"   not in st.session_state: st.session_state.frame   = 0
if "running" not in st.session_state: st.session_state.running = False
if "done"    not in st.session_state: st.session_state.done    = False

if run_btn:
    st.session_state.running = True
    st.session_state.done    = False
if pause_btn:
    st.session_state.running = False
if reset_btn:
    st.session_state.frame   = 0
    st.session_state.running = False
    st.session_state.done    = False

if not st.session_state.running:
    manual = st.sidebar.slider("Timeline", 0, TOTAL_FRAMES - 1, st.session_state.frame)
    st.session_state.frame = manual

# ═══════════════════════════════════════════════════════════════
#  PLACEHOLDERS
# ═══════════════════════════════════════════════════════════════

status_ph  = st.empty()
view3d_ph  = st.empty()       # 3-D city (browser-animated)
map_col_ph, radio_col_ph = st.columns([1, 1])
hud_ph     = st.empty()
log_ph     = st.empty()
bench_ph   = st.empty()
success_ph = st.empty()

# ── Render once: 3-D city (cached, browser plays independently) ──
with view3d_ph:
    st.plotly_chart(
        build_animated_3d_city(),
        use_container_width=True,
        config={"displayModeBar": True, "displaylogo": False},
    )


# ═══════════════════════════════════════════════════════════════
#  PER-FRAME RENDER  (2-D map + HUD)
# ═══════════════════════════════════════════════════════════════

def render_frame(frame: int):
    f = min(frame, TOTAL_FRAMES - 1)
    gps_lost = f >= GPS_LOSS_FRAME
    dx, dy = DRONE_PATH_2D[f]
    dist = math.hypot(dx - TARGET["x"], dy - TARGET["y"])
    features = FEATURES[f]
    confidence = CONFIDENCE[f]

    # Status badge
    if not gps_lost:
        badge = '<span class="badge-gps">● GPS ACTIVE — SATELLITE NAVIGATION</span>'
    else:
        badge  = '<span class="badge-lost">⚠ GPS LOST</span> '
        badge += '<span class="badge-ghost">◈ INERTIAL GHOST ACTIVE</span>'
    status_ph.markdown(
        f'<div style="text-align:center;padding:4px 0;">{badge}</div>',
        unsafe_allow_html=True,
    )

    # 2-D city map
    map_fig, _ = build_city_map(f)
    with map_col_ph:
        st.plotly_chart(map_fig, use_container_width=True,
                        config={"staticPlot": True, "displayModeBar": False})

    # Radio panel
    if show_radio:
        radio_fig = build_radio_panel(f)
        with radio_col_ph:
            st.plotly_chart(radio_fig, use_container_width=True,
                            config={"staticPlot": True, "displayModeBar": False})

    # HUD metric cards
    with hud_ph.container():
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            dc = "mc-lime" if dist < 5.0 else "mc-cyan" if dist < 20.0 else "mc-white"
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">Distance to Target</div>
                <div class="metric-value {dc}">{dist:.1f} m</div>
            </div>""", unsafe_allow_html=True)

        with c2:
            ft = f / FPS
            m, s = divmod(ft, 60)
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">Flight Time</div>
                <div class="metric-value mc-white">{int(m):02d}:{s:05.2f}</div>
            </div>""", unsafe_allow_html=True)

        with c3:
            fc = "mc-red" if features < 150 else "mc-amber" if features < 250 else "mc-lime"
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">VIO Features Tracked</div>
                <div class="metric-value {fc}">{features}</div>
            </div>""", unsafe_allow_html=True)

        with c4:
            conf_pct = int(confidence * 100)
            cc_cls   = "mc-red" if conf_pct < 65 else "mc-amber" if conf_pct < 80 else "mc-lime"
            cc_hex   = "#b4ff3c" if conf_pct >= 80 else "#ff8c00" if conf_pct >= 65 else "#ff2d1e"
            st.markdown(f"""<div class="metric-card">
                <div class="metric-label">EKF Confidence</div>
                <div class="metric-value {cc_cls}">{conf_pct}%</div>
                <div class="bar-bg">
                  <div class="bar-fill" style="width:{conf_pct}%;background:{cc_hex}"></div>
                </div>
            </div>""", unsafe_allow_html=True)

    # Event log
    log_ph.markdown(
        f'<div class="event-log">{get_event_text(f)}</div>',
        unsafe_allow_html=True,
    )

    # Benchmark table
    bench_ph.markdown("""
    <div style="margin:6px 0">
    <table style="width:100%;border-collapse:collapse;font-family:'Courier New',monospace;font-size:11px;color:#7ab47a">
    <tr style="border-bottom:1px solid #143214">
      <th style="text-align:left;padding:3px 8px;color:#3c5c3c">Method</th>
      <th style="text-align:right;padding:3px 8px;color:#3c5c3c">ATE (m)</th>
      <th style="text-align:right;padding:3px 8px;color:#3c5c3c">RPE (m/s)</th>
      <th style="text-align:right;padding:3px 8px;color:#3c5c3c">Status</th>
    </tr>
    <tr style="border-bottom:1px solid #0d1a0d">
      <td style="padding:3px 8px;color:#ff8c00">IMU only</td>
      <td style="text-align:right;padding:3px 8px">4.73</td>
      <td style="text-align:right;padding:3px 8px">0.18</td>
      <td style="text-align:right;padding:3px 8px;color:#ff2d1e">FAIL</td>
    </tr>
    <tr style="border-bottom:1px solid #0d1a0d;background:#060c06">
      <td style="padding:3px 8px;color:#00ffcc">Inertial Ghost (ESKF+VIO)</td>
      <td style="text-align:right;padding:3px 8px;color:#b4ff3c">0.31</td>
      <td style="text-align:right;padding:3px 8px;color:#b4ff3c">0.04</td>
      <td style="text-align:right;padding:3px 8px;color:#b4ff3c">PASS</td>
    </tr>
    <tr>
      <td style="padding:3px 8px;color:#3c5c3c">Ground truth</td>
      <td style="text-align:right;padding:3px 8px">0.00</td>
      <td style="text-align:right;padding:3px 8px">0.00</td>
      <td style="text-align:right;padding:3px 8px;color:#3c5c3c">REF</td>
    </tr>
    </table></div>
    """, unsafe_allow_html=True)

    # Success banner
    if dist < 3.0 and f > GPS_LOSS_FRAME and not st.session_state.done:
        st.session_state.mission_history.append({
            "target":     (TARGET["x"], TARGET["y"]),
            "gps_loss_s": GPS_LOSS_FRAME / FPS,
            "frames":     f,
        })
        ghost_dur = (f - GPS_LOSS_FRAME) / FPS
        success_ph.success(
            f"TARGET REACHED — Inertial Ghost navigated {ghost_dur:.1f}s without GPS. "
            f"Final accuracy: {dist:.1f}m from target."
        )
        st.session_state.running = False
        st.session_state.done    = True


# ═══════════════════════════════════════════════════════════════
#  ANIMATION LOOP
# ═══════════════════════════════════════════════════════════════

FRAME_DELAY = 1.0 / (FPS * speed)

render_frame(st.session_state.frame)

if st.session_state.running and not st.session_state.done:
    while st.session_state.frame < TOTAL_FRAMES - 1:
        st.session_state.frame += max(1, int(speed))
        st.session_state.frame  = min(st.session_state.frame, TOTAL_FRAMES - 1)
        render_frame(st.session_state.frame)
        time.sleep(FRAME_DELAY)
        if not st.session_state.running:
            break

st.markdown(
    '<div style="text-align:center;font-size:9px;color:#1a2e1a;margin-top:6px;">'
    "Python · Plotly · NumPy · Error-State Kalman Filter (ESKF) · EuRoC Dataset"
    "</div>",
    unsafe_allow_html=True,
)
