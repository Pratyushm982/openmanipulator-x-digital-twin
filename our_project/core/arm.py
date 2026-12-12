"""Arm controller: one target per arm, one owner at a time.

Evolved from the original JointController. Kept: rate-limited manual targets,
E-STOP that freezes commands at the measured pose, explicit Resume, gradual
Home, keyboard modes 1/2 with the same key bindings. Added: a motion queue
(synchronised joint moves, Cartesian lines, playback) that owns the arm while
running, pause/speed control, and frame transforms for multi-arm scenes.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from our_project.backends.base import ArmIO, local_to_world, world_to_local
from our_project.core import kinematics as K
from our_project.core.config import RobotConfig
from our_project.core.motion import (Hold, JointMove, LineMove, PlanError, Segment, clamp_pose,
                                     joint_move_time)

# Keyboard mode 1: direct keys (same as the original app).
DIRECT_KEYS = {"q": (0, -1), "w": (0, 1), "e": (1, -1), "r": (1, 1), "a": (2, -1), "s": (2, 1),
               "d": (3, -1), "f": (3, 1), "t": (4, -1), "g": (4, 1)}
SELECT_KEYS = {"1": 0, "2": 1, "3": 2, "4": 3, "5": 4}


class ArmController:
    def __init__(self, io: ArmIO, cfg: RobotConfig, label: str = "Arm"):
        self.io = io
        self.cfg = cfg
        self.label = label
        self.limits = cfg.limits
        self.arm_limits = cfg.arm_limits
        measured = io.read()
        self.targets = clamp_pose(measured, self.limits)
        self.cmd = self.targets.copy()
        self.vel = np.zeros(5)         # manual-follow velocity (acceleration-limited)
        self.blocked = [0, 0, 0, 0, 0]  # per joint: +1/-1 = pushing against something in that direction
        self.blocked_show = np.zeros(5)  # seconds left to show "blocked" in the GUI
        self.estopped = False
        self.mode = 1                  # keyboard: None off, 1 direct, 2 select+arrows
        self.selected_joint = None
        self.queue: list[Segment] = []
        self.segment: Segment | None = None
        self.seg_t = 0.0
        self.owner: str | None = None
        self.paused = False
        self.speed = 1.0               # playback speed chosen by the user
        self.rate_scale = 1.0          # < 1 while real motors follow this arm (Hardware / Twin)
        self._on_done: Callable[[bool], None] | None = None
        self.status = "Ready"
        self.io.write(self.cmd)

    # --- state ------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self.segment is not None or bool(self.queue)

    @property
    def homing(self) -> bool:
        return self.owner == "home" and self.busy

    def measured(self) -> np.ndarray:
        return self.io.read()

    def tcp_local(self) -> tuple[np.ndarray, float]:
        return K.fk(self.measured())

    def tcp_world(self) -> np.ndarray:
        p, _ = self.tcp_local()
        return local_to_world(p, self.io.base_pos, self.io.base_yaw)

    def to_local(self, p_world) -> np.ndarray:
        return world_to_local(p_world, self.io.base_pos, self.io.base_yaw)

    def to_world(self, p_local) -> np.ndarray:
        return local_to_world(p_local, self.io.base_pos, self.io.base_yaw)

    @property
    def progress(self) -> float:
        if self.segment is None:
            return 0.0
        return min(1.0, self.seg_t / max(self.segment.duration, 1e-6))

    # --- manual input -----------------------------------------------------
    def set_target(self, index: int, value: float) -> bool:
        if self.estopped or self.busy:
            return False
        lo, hi = self.limits[index]
        self.targets[index] = min(max(float(value), lo), hi)
        return True

    def set_mode(self, mode):
        if mode not in (None, 1, 2):
            raise ValueError("Keyboard mode must be None, 1 or 2.")
        if not self.estopped:
            self.mode = mode
            self.selected_joint = None

    def set_gripper(self, closed: bool):
        return self.set_target(4, self.cfg.gripper_closed if closed else self.cfg.gripper_open)

    # --- motion -----------------------------------------------------------
    def run(self, segments: list[Segment], owner: str = "motion",
            on_done: Callable[[bool], None] | None = None) -> bool:
        if self.estopped:
            self.status = "E-STOP active - press Resume first."
            return False
        if not segments:
            return False
        self.stop_motion(silent=True)
        self.queue = list(segments)
        self.owner = owner
        self._on_done = on_done
        self.paused = False
        self._next_segment()
        return True

    def _next_segment(self):
        self.segment = self.queue.pop(0) if self.queue else None
        self.seg_t = 0.0
        if self.segment is not None:
            self.status = self.segment.label

    def stop_motion(self, silent: bool = False):
        was_busy = self.busy
        cb = self._on_done
        self.queue = []
        self.segment = None
        self.owner = None
        self._on_done = None
        self.paused = False
        self.targets = self.cmd.copy()
        self.vel[:] = 0.0
        if was_busy and not silent:
            self.status = "Motion stopped."
        if was_busy and cb:
            cb(False)

    def plan_to_pose(self, pose, label="Move", start=None) -> JointMove:
        start = self.cmd if start is None else start
        goal = clamp_pose(pose, self.limits)
        m = self.cfg.motion
        return JointMove(start, goal, joint_move_time(start, goal, m["max_joint_speed"], m["min_move_time"]), label)

    def go_pose(self, pose, label="Move", owner="motion", on_done=None) -> bool:
        return self.run([self.plan_to_pose(pose, label)], owner, on_done)

    def start_home(self, pose_name: str = "home"):
        if self.estopped or self.busy:
            return False
        pose = list(self.cfg.poses[pose_name])
        return self.go_pose(pose, f"Homing ({pose_name})", owner="home")

    def solve_local(self, xyz_local, pitch: float | None = None, seed=None) -> K.IKSolution:
        seed = self.cmd[:4] if seed is None else seed
        if pitch is None:
            return K.ik_auto_pitch(xyz_local, K.PITCH_DOWN, self.arm_limits, seed)
        return K.ik(xyz_local, pitch, self.arm_limits, seed)

    def move_to_xyz(self, xyz_world, pitch: float | None = None, straight: bool = False,
                    keep_pitch: bool = False):
        """Cartesian move. Returns (ok, message). Gripper is unchanged.
        keep_pitch: hold the gripper's current angle; if the target cannot be
        reached at that angle, use the nearest angle that works."""
        if self.estopped:
            return False, "E-STOP active - press Resume first."
        if self.busy:
            return False, "Arm is busy - stop the current motion first."
        local = self.to_local(xyz_world)
        if keep_pitch:
            sol = K.ik_auto_pitch(local, K.fk(self.cmd)[1], self.arm_limits, self.cmd[:4],
                                  step=math.radians(0.5))
        else:
            sol = self.solve_local(local, pitch)
        if not sol.ok:
            return False, sol.message
        if straight:
            try:
                seg = LineMove(self.cmd, K.fk(self.cmd)[0], local, self.cmd[4], self.cfg.motion["cartesian_speed"],
                               sol.pitch, self.arm_limits, "Cartesian line",
                               max_joint_speed=self.cfg.motion["max_joint_speed"])
            except PlanError as exc:
                return False, str(exc)
            self.run([seg])
        else:
            self.go_pose([*sol.q, self.cmd[4]], "Cartesian move")
        return True, f"{sol.message} Pitch {math.degrees(sol.pitch):.0f} deg."

    # --- safety -------------------------------------------------------------
    def emergency_stop(self):
        self.stop_motion(silent=True)
        self.estopped = True
        self.mode = None
        self.selected_joint = None
        self.targets = clamp_pose(self.measured(), self.limits)
        self.cmd = self.targets.copy()
        self.vel[:] = 0.0
        self.io.write(self.cmd)
        self.status = "E-STOP: holding at measured position."

    def resume(self):
        self.targets = clamp_pose(self.measured(), self.limits)
        self.cmd = self.targets.copy()
        self.vel[:] = 0.0
        self.blocked = [0] * 5
        self.estopped = False
        self.mode = None
        self.selected_joint = None
        self.io.write(self.cmd)
        self.status = "Resumed from measured position."

    # --- loop ---------------------------------------------------------------
    def update(self, dt: float, keys: set[str] = frozenset(), blocked: set[int] = frozenset()):
        dt = min(max(float(dt), 0.0), 0.1)
        if self.estopped:
            self.io.write(self.cmd)
            return
        if self.segment is not None:
            if not self.paused:
                self.seg_t += dt * self.effective_speed
            seg = self.segment
            self.cmd = clamp_pose(seg.sample(min(self.seg_t, seg.duration)), self.limits)
            self.targets = self.cmd.copy()
            if self._stalled(self.cfg.motion["task_stall_error"]):
                self._stop_blocked()
            elif self.seg_t >= seg.duration:
                self._next_segment()
                if self.segment is None:
                    cb = self._on_done
                    self.owner = None
                    self._on_done = None
                    self.status = "Motion complete."
                    if cb:
                        cb(True)
        else:
            self._keyboard(dt * self.rate_scale, keys, blocked)
            self._follow(dt * self.rate_scale)
            if self.owner != "mirror":
                self._hold_at_contact()
                self.blocked_show = np.maximum(self.blocked_show - dt, 0.0)
                self.blocked_show[[j for j in range(4) if self.blocked[j]]] = 1.0
        self.io.write(self.cmd)

    # --- physical contact ----------------------------------------------------
    def _stalled(self, limit: float) -> bool:
        err = np.abs(self.cmd[:4] - self.measured()[:4])
        return bool(np.any(err > limit))

    def _hold_at_contact(self):
        """Manual control: when something physically stops a joint (table,
        object, the other arm), the command and the slider stop just past the
        joint's real position instead of running ahead. Otherwise the joint
        would leap to the far-away command the moment the obstacle moves."""
        lim = self.cfg.motion["stall_error"]
        hold = 0.35 * lim               # gentle push while blocked: small snap when freed
        q = self.measured()
        for j in range(4):
            err = self.cmd[j] - q[j]
            sign = 1 if err > 0 else -1
            if abs(err) > lim or (self.blocked[j] == sign and abs(err) > hold):
                self.cmd[j] = q[j] + sign * hold
                self.vel[j] = 0.0
                if (self.targets[j] - self.cmd[j]) * sign > 0:
                    self.targets[j] = self.cmd[j]
                self.blocked[j] = sign
            elif abs(err) < 0.5 * hold:
                self.blocked[j] = 0

    def _stop_blocked(self):
        """Automated motion: a joint is held back by a collision. Stop and hold
        where the arm really is (no jump when the obstacle goes away)."""
        q = self.measured()
        bad = [self.cfg.joints[j].label for j in range(4) if abs(self.cmd[j] - q[j]) > self.cfg.motion["task_stall_error"]]
        self.cmd[:4] = q[:4]
        self.stop_motion(silent=True)
        self.status = f"Stopped: {', '.join(bad)} blocked by a collision."

    @property
    def effective_speed(self) -> float:
        """How fast motion segments are played. The Teach page speed (0.5x /
        1x / 2x) applies to playback only. With real motors attached the whole
        motion is stretched in time (same path, lower joint speeds), and fast
        playback (2x) is not allowed."""
        speed = self.speed if self.owner == "playback" else 1.0
        if self.rate_scale < 1.0:
            return min(speed, 1.0) * self.rate_scale
        return speed

    def _keyboard(self, dt, keys, blocked):
        m = self.cfg.motion
        directions = [0, 0, 0, 0, 0]
        if self.mode == 1:
            for k, (j, s) in DIRECT_KEYS.items():
                if k in keys and j not in blocked:
                    directions[j] += s
        elif self.mode == 2:
            sel = [j for k, j in SELECT_KEYS.items() if k in keys]
            self.selected_joint = max(sel) if sel else None
            if self.selected_joint is not None and self.selected_joint not in blocked:
                directions[self.selected_joint] = (("right" in keys) - ("left" in keys)
                                                   + ("up" in keys) - ("down" in keys))
        for j, s in enumerate(directions):
            s = max(-1, min(1, s))
            if s:
                speed = m["jog_gripper_speed"] if j == 4 else m["jog_joint_speed"]
                lo, hi = self.limits[j]
                self.targets[j] = min(max(self.targets[j] + s * speed * dt, lo), hi)

    def _follow(self, dt):
        """Move commands toward the manual targets (sliders, typed values,
        keys) with limited speed AND limited acceleration: the arm speeds up
        and slows down smoothly and stops exactly on the target."""
        if dt <= 0:
            return
        m = self.cfg.motion
        for j in range(5):
            vmax = m["manual_gripper_rate"] if j == 4 else m["manual_follow_rate"]
            amax = m["manual_gripper_accel"] if j == 4 else m["manual_accel"]
            diff = self.targets[j] - self.cmd[j]
            v = self.vel[j]
            if abs(diff) < 1e-7 and abs(v) < amax * dt:
                self.cmd[j], self.vel[j] = self.targets[j], 0.0
                continue
            # Fastest speed from which we can still brake to a stop on the target.
            v_des = math.copysign(min(vmax, math.sqrt(2.0 * amax * abs(diff))), diff)
            v += max(-amax * dt, min(amax * dt, v_des - v))
            step = v * dt
            if abs(step) >= abs(diff) and step * diff > 0:
                self.cmd[j], self.vel[j] = self.targets[j], 0.0
            else:
                self.cmd[j] += step
                self.vel[j] = v


__all__ = ["ArmController", "Hold", "JointMove", "LineMove", "PlanError"]
