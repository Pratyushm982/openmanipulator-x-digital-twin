"""Session: one running robot cell (world + arms + grasp + tasks + recorder).

Shared by the GUI and the headless tests, so the tests exercise exactly the
code path the demo uses.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from our_project.backends.sim import SimWorld
from our_project.core.arm import ArmController
from our_project.core.config import ASSETS, load_config
from our_project.core.grasp import PHYSICS, GraspMonitor
from our_project.core.motion import clamp_pose
from our_project.core.recorder import Recorder
from our_project.core.tasks import TaskContext, TaskRunner

CONTROL_SUBSTEPS = 2      # physics steps per controller update (2 ms * 2 = 250 Hz)


@dataclass
class LogEntry:
    t: float
    level: str
    msg: str


class Session:
    def __init__(self, scene: str = "single"):
        self.scene = scene
        self.cfg = load_config()
        self.world = SimWorld(ASSETS / f"scene_{scene}.xml")
        self.log_entries: deque[LogEntry] = deque(maxlen=300)
        labels = {"a1": "Arm A", "a2": "Arm B"}
        start = self.cfg.poses["home"]
        for io in self.world.arms.values():          # initial condition: arms at home
            for adr, v in zip(io.qadr, start):
                self.world.data.qpos[adr] = v
            fr = self.world.model.joint(f"{io.prefix}finger_r").qposadr[0]
            self.world.data.qpos[fr] = start[4]
        import mujoco
        mujoco.mj_forward(self.world.model, self.world.data)
        self.arms = {n: ArmController(io, self.cfg, labels.get(n, n)) for n, io in self.world.arms.items()}
        self.grasp = {n: GraspMonitor(self.arms[n], io, self.world) for n, io in self.world.arms.items()}
        self.ctx = TaskContext(self.world, self.arms, self.grasp, self.cfg, self.log)
        self.runner = TaskRunner(self.ctx)
        self.recorder = Recorder()
        self.record_arm = "a1"
        self.waypoints: list[dict] = []
        self.grasp_mode = PHYSICS
        self.estop_hooks: list = []       # e.g. the hardware link: E-STOP also removes motor torque
        self.log(f"Scene '{scene}' loaded: {len(self.arms)} arm(s), {len(self.world.objects)} object(s).", "info")
        self.log("Grasp mode: PHYSICS (contact friction only).", "info")

    # --- logging ---------------------------------------------------------------
    def log(self, msg: str, level: str = "info"):
        self.log_entries.append(LogEntry(self.world.sim_time if hasattr(self, "world") else 0.0, level, msg))

    # --- control -----------------------------------------------------------------
    def set_grasp_mode(self, mode: str):
        self.grasp_mode = mode
        for g in self.grasp.values():
            g.set_mode(mode)
        self.log(f"Grasp mode: {mode.upper()}" + (" (labelled virtual attachment)" if mode != PHYSICS else ""),
                 "warn" if mode != PHYSICS else "info")

    def estop(self):
        for hook in self.estop_hooks:
            try:
                hook()
            except Exception as exc:          # E-STOP must always reach the sim arms
                self.log(f"E-STOP hook failed: {exc}", "error")
        self.runner.stop("E-STOP")
        for arm in self.arms.values():
            arm.emergency_stop()
        if self.recorder.recording:
            self.recorder.stop()
        self.log("EMERGENCY STOP - all arms holding position.", "error")

    def resume(self):
        for arm in self.arms.values():
            arm.resume()
        self.log("Resumed from measured positions.", "ok")

    def sync_arm(self, arm_name: str, q) -> None:
        """Snap a simulated arm (model and controller) to a measured pose,
        e.g. the real arm's present position before torque-on or in mirror mode."""
        import mujoco
        arm = self.arms[arm_name]
        io = self.world.arms[arm_name]
        q = clamp_pose(np.asarray(q, dtype=float), arm.limits)
        arm.stop_motion(silent=True)
        for adr, v in zip(io.qadr, q):
            self.world.data.qpos[adr] = v
        fr = self.world.model.joint(f"{io.prefix}finger_r").qposadr[0]
        self.world.data.qpos[fr] = q[4]
        m = self.world.model
        for jn in ("joint1", "joint2", "joint3", "joint4", "finger_l", "finger_r"):
            self.world.data.qvel[m.joint(f"{io.prefix}{jn}").dofadr[0]] = 0.0
        mujoco.mj_forward(self.world.model, self.world.data)
        arm.targets = q.copy()
        arm.cmd = q.copy()
        arm.vel[:] = 0.0
        io.write(arm.cmd)

    def stop_all(self):
        self.runner.stop("Stopped by operator")
        for arm in self.arms.values():
            arm.stop_motion()

    def home_all(self):
        self.runner.stop("Home requested")
        for arm in self.arms.values():
            arm.stop_motion(silent=True)
            arm.start_home()
        self.log("Homing all arms.", "info")

    def reset_scene(self):
        self.runner.stop("Scene reset")
        self.world.reset_objects()
        self._clear_grasps()
        self.log("Objects reset to their start positions.", "info")

    def _clear_grasps(self):
        for g in self.grasp.values():
            g.welded = None
            g.held = None

    def full_reset(self):
        """RESET (simulation only): objects back to their start positions and
        every simulated arm placed at home instantly (also clears E-STOP).
        Never used while real motors follow the model - the GUI refuses it."""
        self.runner.stop("Full reset")
        if self.recorder.recording:
            self.recorder.stop()
        self.world.reset_objects()
        self._clear_grasps()
        home = self.cfg.poses["home"]
        for name, arm in self.arms.items():
            arm.estopped = False
            arm.mode = 1
            arm.paused = False
            self.sync_arm(name, home)
            arm.status = "Reset to home."
        self.log("Full reset: objects and arms back to their start positions.", "ok")

    def set_speed_scale(self, scale: float):
        """Slow all arm motion (tasks, Home, sliders, keys, playback) by this factor."""
        for arm in self.arms.values():
            arm.rate_scale = float(scale)

    # --- stepping ----------------------------------------------------------------
    def step(self, wall_dt: float, keys=frozenset(), blocked=frozenset(), active_arm: str = "a1"):
        ts = self.world.model.opt.timestep
        n = min(int(round(max(wall_dt, 0.0) * self.world.time_scale / ts)), 60)
        remaining = n
        while remaining > 0:
            k = min(CONTROL_SUBSTEPS, remaining)
            for name, arm in self.arms.items():
                arm.update(k * ts, keys if name == active_arm else frozenset(),
                           blocked if name == active_arm else frozenset())
            self.world.step_n(k)
            remaining -= k
        self.world.note_rtf(wall_dt, n * ts)
        for g in self.grasp.values():
            g.update()
        self.runner.update()
        if self.recorder.recording:
            self.recorder.sample(self.world.sim_time, self.arms[self.record_arm].cmd)

    def run_headless(self, seconds: float, dt: float = 1 / 60):
        for _ in range(int(seconds / dt)):
            self.step(dt)

    def run_task_headless(self, name: str, gen, timeout: float = 60.0, dt: float = 1 / 60) -> bool:
        if not self.runner.start(name, gen):
            return False
        t = 0.0
        while self.runner.running and t < timeout:
            self.step(dt)
            t += dt
        if self.runner.running:
            self.runner.stop("timeout")
        return bool(self.runner.ok)

    # --- waypoints ----------------------------------------------------------------
    def add_waypoint(self, arm_name: str = "a1") -> str:
        arm = self.arms[arm_name]
        if arm.estopped:
            return "Resume first."
        p, pitch = arm.tcp_local()
        self.waypoints.append({"arm": arm_name, "xyz": arm.to_world(p).tolist(), "pitch": float(pitch),
                               "grip": float(arm.cmd[4])})
        return f"Waypoint {len(self.waypoints)} added."

    def last_logs(self, n: int = 8):
        return list(self.log_entries)[-n:]


def fmt_xyz(p) -> str:
    return f"X {p[0]:+.3f}  Y {p[1]:+.3f}  Z {p[2]:+.3f}"


def deg(a: float) -> float:
    return math.degrees(a)
