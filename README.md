<h1 align="center">OPEN-X Control</h1>

<h4 align="center">A physics-based digital twin and control suite for the <a href="https://emanual.robotis.com/docs/en/platform/openmanipulator_x/overview/" target="_blank">ROBOTIS OpenManipulator-X</a>, built on <a href="https://mujoco.org" target="_blank">MuJoCo</a>.</h4>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/MuJoCo-3.x-orange.svg" alt="MuJoCo">
  <img src="https://img.shields.io/badge/DYNAMIXEL-Protocol%202.0-red.svg" alt="DYNAMIXEL">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License"></a>
</p>

<p align="center">
  <a href="#summary">Summary</a> •
  <a href="#key-features">Key Features</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#project-structure">Project Structure</a> •
  <a href="#documentation">Documentation</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

<p align="center">
  <img src="docs/images/dual_handover.png" alt="Dual-arm handover" width="49%">
  <img src="docs/images/panel_demos.png" alt="Control panel" width="49%">
</p>

## Summary

OPEN-X Control lets you program and demonstrate an OpenManipulator-X arm without risking the real one.
A MuJoCo simulation, a control panel and a motor layer share one controller, so what works in the
simulation is the same code that drives the hardware.

## Key Features

* **Physics-based digital twin** — MuJoCo model of the OpenManipulator-X with torque-limited servos,
  rubber finger pads and real contact. Objects are held by **friction only**, not glued to the gripper.
* **Closed-form kinematics** — exact FK / IK for position + gripper pitch, both elbow solutions,
  joint-limit aware. Instant, no iteration error.
* **Smooth, safe motion** — minimum-jerk joint moves, straight-line Cartesian moves,
  hard 1.0 rad/s joint speed limit, contact stop (the arm never "jumps" when an obstacle is removed).
* **One-click pick & place** — collision-checked before moving; tilts the gripper automatically to
  reach objects up to ~37 cm away and places them upright. Sub-millimetre placement in simulation.
* **Dual-arm cooperation** — relay, mid-air handover and parallel jobs with a shared-zone interlock;
  the two arms physically collide with each other, never with themselves.
* **Full control panel** — joint sliders, keyboard jog, Cartesian targets, clickable workspace map,
  waypoints, teach & replay, camera presets and a one-click showcase.
* **Real hardware ready** — DYNAMIXEL U2D2 link (Protocol 2.0, Sync Read/Write) with three modes:
  *Simulation*, *Hardware* (sim drives the arm) and *Twin* (the arm drives the sim).
  Includes a **mock motor bus** so you can try it all without an arm.
* **E-STOP everywhere** — `Space` freezes all motion and removes motor torque.
* **Tested** — 45 automated tests covering kinematics, physics, tasks, dual-arm and hardware.

## How To Use

To clone and run this application, you'll need [Git](https://git-scm.com) and
[Python 3.12+](https://www.python.org/downloads/). From your command line:

```bash
# Clone this repository
git clone https://github.com/Pratyushm982/openmanipulator-x-digital-twin.git

# Go into the repository
cd openmanipulator-x-digital-twin

# Create a virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt

# Run the single-arm scene
python -m our_project.main

# ...or the two-arm cooperation scene
python -m our_project.main --scene dual
```

Two windows open: the control panel and the MuJoCo 3D view. Go to **Demos** and press
**RUN FULL SHOWCASE**, or drive the arm yourself from the **Manual** page.

| Key | Action |
|---|---|
| `Space` | E-STOP |
| `Esc` | Stop current motion |
| `q/w` `e/r` `a/s` `d/f` `t/g` | Jog joints 1–4 and the gripper |
| `1`–`5` + arrows | Select a joint and jog it |

Useful options: `--page <name>` to open a specific page, `--no-viewer` to skip the 3D window.

> **Note**
> To drive a real arm, connect a U2D2 and open the **Hardware** page. Read the
> [first power-up checklist](docs/GUIDE.md#first-power-up-checklist) before enabling torque.

### Run the tests

```bash
python -m pytest -q                 # all tests
python -m pytest -q -m "not slow"   # fast subset
```

## Project Structure

```
openmanipulator-x-digital-twin/
├── our_project/
│   ├── main.py               # entry point (python -m our_project.main)
│   ├── config/
│   │   └── openx_arm.json    # joints, limits, motor IDs, poses, motion, grasp & hardware settings
│   ├── assets/
│   │   ├── openx_arm.xml     # MuJoCo robot model
│   │   ├── scene_single.xml  # one arm, box, ball, target spots
│   │   ├── scene_dual.xml    # two arms, shared pad, shelf, tall block
│   │   └── meshes/           # STL meshes
│   ├── core/                 # robotics logic (no GUI, no hardware dependencies)
│   │   ├── kinematics.py     #   closed-form FK / IK
│   │   ├── motion.py         #   minimum-jerk & straight-line motion
│   │   ├── arm.py            #   ArmController: command ownership, E-STOP, contact stop
│   │   ├── grasp.py          #   grasp monitor
│   │   ├── tasks.py          #   pick & place planner
│   │   ├── demos.py          #   single & dual-arm demos
│   │   ├── recorder.py       #   teach & replay
│   │   ├── workspace.py      #   reach maps
│   │   └── session.py        #   ties everything together (used by GUI and tests)
│   ├── backends/             # ArmIO implementations
│   │   ├── base.py           #   ArmIO interface
│   │   ├── sim.py            #   MuJoCo
│   │   ├── dynamixel.py      #   U2D2 / DYNAMIXEL Protocol 2.0
│   │   └── mock_dxl.py       #   in-memory fake motor bus
│   └── gui/                  # pygame control panel + MuJoCo viewer overlays
│       ├── app.py
│       ├── ui.py, theme.py, viewer.py, hardware_ctl.py
│       └── panels/
├── tests/                    # pytest suite
├── docs/
│   ├── GUIDE.md              # user & developer guide
│   └── images/
├── requirements.txt
├── pytest.ini
└── LICENSE
```

The GUI never touches MuJoCo or the serial port directly: every input goes through `ArmController`,
and simulation and hardware share one `ArmIO` interface — so the same code drives the model, the mock
bus and the real motors.

## Documentation

* **[User & Developer Guide](docs/GUIDE.md)** — control panel, demos, hardware setup, configuration,
  architecture, tests, troubleshooting.

## Hardware

| Item | Value |
|---|---|
| Robot | ROBOTIS OpenManipulator-X (4-DOF + gripper) |
| Motors | 5× DYNAMIXEL XM430-W350-T, IDs 11–15 |
| Interface | ROBOTIS U2D2 + power hub, 12 V |
| Bus | TTL, 1 Mbps, DYNAMIXEL Protocol 2.0 |

The hardware layer has been tested against the mock bus; tune gains and re-measure the gripper ticks on
your own arm before trusting them (see the [guide](docs/GUIDE.md#5-connecting-a-real-arm)).

## Credits

- [openmanipulator-mujoco-sim](https://github.com/Flux-15/openmanipulator-mujoco-sim) — the robot model and meshes started from it
- [openmanipulator-x-full-control](https://github.com/Vedant28082005/openmanipulator-x-full-control) (MIT) — the motor link design is adapted from it

## License

MIT — see [LICENSE](LICENSE).
