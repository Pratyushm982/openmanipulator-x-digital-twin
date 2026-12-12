# OPEN-X Control — User Guide

A short, practical guide to installing, running, configuring and extending OPEN-X Control.

**Contents**

1. [Installation](#1-installation)
2. [Running the app](#2-running-the-app)
3. [The control panel](#3-the-control-panel)
4. [Demos](#4-demos)
5. [Connecting a real arm](#5-connecting-a-real-arm)
6. [Configuration](#6-configuration)
7. [Architecture](#7-architecture)
8. [Using the core from Python](#8-using-the-core-from-python)
9. [Testing](#9-testing)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Installation

Requirements: **Python 3.12+** (developed on 3.14), Windows / Linux / macOS. A GPU is not required.

```bash
git clone https://github.com/Pratyushm982/openmanipulator-x-digital-twin.git
cd openmanipulator-x-digital-twin
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Dependencies: `mujoco` (physics + 3D viewer), `numpy`, `pygame-ce` (control panel),
`dynamixel-sdk` (motor bus), `pillow`, `pytest`.

## 2. Running the app

```bash
python -m our_project.main                  # single arm, box + ball
python -m our_project.main --scene dual     # two arms facing each other
```

| Option | Meaning |
|---|---|
| `--scene single\|dual` | Which scene to load (default `single`) |
| `--page <name>` | Start page: `manual`, `cartesian`, `workspace`, `waypoints`, `teach`, `pick`, `scene`, `demos`, `hardware` |
| `--no-viewer` | Do not open the MuJoCo 3D window (panel only) |
| `--screenshot out.png --frames N` | Render N frames headless, save the panel as PNG, exit |

Two windows open: the **control panel** and the **MuJoCo 3D view**.
In the 3D view, left-drag rotates and right-drag pans; camera presets are on the *Scene* page.

### Keyboard

| Key | Action |
|---|---|
| `Space` | **E-STOP** — freeze all motion (and remove motor torque when hardware is connected) |
| `Esc` | Stop the current motion |
| `q/w` `e/r` `a/s` `d/f` `t/g` | Jog base, shoulder, elbow, wrist, gripper (keyboard mode 1, Manual page) |
| `1`–`5` + arrows | Select a joint and jog it (keyboard mode 2) |

## 3. The control panel

<p align="center"><img src="images/panel_manual.png" width="80%"></p>

The header shows the operating mode (Simulation / Hardware / Twin), the arm and grasp mode, and the
**RESET**, **HOME**, **STOP** and **E-STOP** buttons. The right column always shows live joint angles,
the tool position, the running task and an event log.

| Page | What it does |
|---|---|
| **Manual** | Joint sliders, typed values, keyboard jog, named poses, gripper open/close. If a joint is blocked by the table, an object or the other arm, the slider stops at the contact and the joint is tagged *BLOCKED*. |
| **Cartesian** | Type an XYZ target and gripper pitch; choose a joint-space or straight-line path; nudge the tool in 1 mm / 1 cm / 2 cm steps. |
| **Workspace** | Top and side reach maps. Click on the map to send the tool there. |
| **Waypoints** | Build a list of poses, edit them, run them in order, save/load. |
| **Teach & Replay** | Record a motion (from sliders or, in Twin mode, by moving the real arm by hand) and play it back smoothed. |
| **Pick & Place** | Choose an object and a destination (a spot, another object, or any XYZ) and run it in one click. |
| **Scene** | Camera presets and 3D overlays (reach cloud, workspace zones, path trace). |
| **Demos** | Individual demo cards plus **RUN FULL SHOWCASE**. The running demo's card turns green. |
| **Hardware** | Operating mode, motor table, serial connection. |

**RESET** puts the arms and objects back at their start positions (Simulation mode only).

### Pick & place details

<p align="center"><img src="images/panel_pick_place.png" width="80%"></p>

- Up to ~22 cm from the base the gripper grips straight down. Further out (up to ~37 cm) the planner
  tilts the gripper towards level in 5° steps and places the object at the same tilt so it lands upright.
- Every grasp, approach and lift pose is checked against the table and other objects (≥ 3 mm clearance)
  **before** the arm moves.
- Unstable stacks (anything on a ball, the tall block on a box) are refused up front.
- Objects are held by **physics only** — finger pads squeeze and friction holds. A clearly labelled
  *virtual grip* mode (weld constraint) exists as a fallback.

## 4. Demos

**Single arm:** Cartesian tour, workspace sweep, waypoints, teach & replay, tidy-up (pick & place).

**Dual arm** (`--scene dual`):

| Demo | What happens |
|---|---|
| Relay | Arm A puts the box on the middle pad; arm B carries it to its spot. |
| Relay back | The same in the other direction. |
| Mid-air handover | A presents the tall block top-down, B grips it sideways under A's fingers, A lets go, B stands it on the shelf. |
| Parallel jobs | Both arms pick & place at once; B waits while A is in the shared middle zone (interlock). |

<p align="center"><img src="images/dual_scene.png" width="80%"></p>

## 5. Connecting a real arm

<p align="center"><img src="images/wiring.png" width="80%"></p>

- **Bus:** ROBOTIS U2D2 (USB → TTL) + power hub at 12 V, daisy-chained motors.
- **Protocol:** DYNAMIXEL Protocol 2.0 at 1 Mbps, ~30 Hz control loop.
- **Motors:** 5× DYNAMIXEL **XM430-W350-T**, IDs **11–15** (base, shoulder, elbow, wrist, gripper).

Open the **Hardware** page, pick the serial port and click **Connect**. A built-in **mock bus** lets you
try the whole flow without an arm.

| Mode | Behaviour |
|---|---|
| **Simulation** | Nothing is sent to motors. |
| **Hardware** | The controller drives the real arm; the model shows the same command. |
| **Twin (mirror)** | The real arm drives the model. Torque is normally off so you can move the arm by hand and record it. |

With real motors every motion is slowed to 25 / 50 / 75 % (default 50 %) of simulation speed, and no joint
is ever commanded faster than 1.0 rad/s.

### First power-up checklist

> The hardware layer has been tested against the mock bus only. Go slowly the first time.

1. Connect with **torque OFF**. Check that all 5 IDs answer and the model check passes.
2. In **Twin** mode, move each joint by hand. The model must move the same way. If a joint moves the
   opposite way, fix its `direction` or `offset_rad` in the config.
3. Re-measure the gripper's open and closed ticks (`hardware.gripper_tick_open/closed`).
4. Set a low profile velocity. Enable torque in **Hardware** mode and jog one joint at a time.
5. Only then run pick & place, starting with an empty gripper.

Safety rules built in: enabling torque never moves the arm (the controller first adopts the measured pose),
faulted motors are reported but never rebooted automatically, E-STOP removes torque, and RESET is disabled
while motors are connected.

## 6. Configuration

Everything robot-specific lives in [`our_project/config/openx_arm.json`](../our_project/config/openx_arm.json):

| Section | Contents |
|---|---|
| `joints` | Name, limits, motor model, motor ID, `direction`, `offset_rad` per joint |
| `gripper` | Open / closed finger gap |
| `poses` | `home`, `ready`, `zero`, `park` joint poses |
| `motion` | `max_joint_speed` (rad/s), `min_move_time`, `cartesian_speed`, jog speeds, manual follow / acceleration, stall thresholds, `hardware_speed_scale` |
| `grasp` | Approach / lift heights, fingertip clearance, close and settle times |
| `hardware` | `port`, `baudrate`, `protocol`, `rate_hz`, profile velocity/acceleration, P/I/D gains, gripper ticks and goal current |

Scenes are plain MuJoCo MJCF files in [`our_project/assets/`](../our_project/assets): `openx_arm.xml` (the
robot), `scene_single.xml`, `scene_dual.xml`. Add your own objects there.

## 7. Architecture

<p align="center"><img src="images/architecture.png" width="80%"></p>

Three layers:

- **GUI** (`gui/`) — pygame panel + MuJoCo viewer overlays. It never touches MuJoCo or the serial port.
- **Core** (`core/`) — all robotics logic, independent of the GUI and of the hardware:
  - `kinematics.py` — closed-form FK / IK (x, y, z, gripper pitch), both elbow solutions, limit checks
  - `motion.py` — minimum-jerk joint moves, straight-line Cartesian moves, speed limits
  - `arm.py` — `ArmController`: one owner of each arm's command at a time, E-STOP, contact stop
  - `grasp.py` — grasp monitor (object counted held only when both pads touch it)
  - `tasks.py` / `demos.py` — pick & place planner, single and dual-arm demos
  - `recorder.py`, `workspace.py`, `session.py`, `config.py`
- **Backends** (`backends/`) — all implement one interface, `ArmIO` (read measured joints, write commands):
  `sim.py` (MuJoCo), `dynamixel.py` (U2D2 link), `mock_dxl.py` (in-memory fake bus).

Kinematics in one line: `q1 = atan2(y, x − 12 mm)`; the wrist point is found by stepping back along the
gripper by L3, then shoulder and elbow follow from the L1–L2 triangle (law of cosines). Motion uses the
minimum-jerk profile `s(τ) = 10τ³ − 15τ⁴ + 6τ⁵`.
## 8. Using the core from Python

The `Session` used by the GUI can be driven headless (this is exactly what the tests do):

```python
from our_project.core.session import Session

s = Session("single")          # or "dual"
s.run_headless(2.0)            # step physics for 2 s at 60 Hz, no window
s.home_all()                   # send every arm to its home pose
s.run_headless(3.0)
print(s.last_logs())
```

Look at [`tests/test_tasks.py`](../tests/test_tasks.py) for complete examples of running pick & place and
demos from code.

## 9. Testing

```bash
python -m pytest -q                  # all 45 tests (~70 s)
python -m pytest -q -m "not slow"    # fast subset (~15 s)
```

| File | Covers |
|---|---|
| `test_kinematics.py` | FK matches MuJoCo, IK round trip |
| `test_physics.py` | Scene at rest, grasp holds without slipping |
| `test_tasks.py` | Pick & place accuracy, single and dual-arm demos |
| `test_smooth_and_safety.py` | Speed limits, smoothing, E-STOP |
| `test_speed_and_reset.py` | Hardware speed scale, reset rules |
| `test_contact_and_tilt.py` | Contact stop, tilted-gripper pick & place |
| `test_hardware_mock.py` | DYNAMIXEL link against the mock bus |

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| 3D window does not open | Update GPU drivers, or run with `--no-viewer` |
| `ModuleNotFoundError: our_project` | Run from the repository root with `python -m our_project.main` |
| Serial port not found | Install the U2D2 (FTDI) driver; check the port name (`COM3`, `/dev/ttyUSB0`) |
| Linux: permission denied on port | `sudo usermod -aG dialout $USER`, then log out and back in |
| Motors buzz under load | Lower `position_p_gain` / raise `position_d_gain`, re-tune on your build |
| Joint moves the wrong way on the real arm | Flip that joint's `direction` (or fix `offset_rad`) in the config |
