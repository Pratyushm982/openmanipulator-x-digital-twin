"""Motion segments: smooth, synchronised joint moves and straight Cartesian lines.

Every segment maps elapsed time -> a 5-vector command [q1..q4, gripper].
Cartesian lines are solved and validated in full *before* motion starts, so
an unreachable path is rejected up front instead of half-executed.
"""
from __future__ import annotations

import math

import numpy as np

from our_project.core import kinematics as K


class PlanError(Exception):
    """A motion that cannot be executed (unreachable / outside limits)."""


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


class Segment:
    label = ""
    duration = 0.0

    def sample(self, t: float) -> np.ndarray:
        raise NotImplementedError

    @property
    def end(self) -> np.ndarray:
        return self.sample(self.duration)


class JointMove(Segment):
    """All joints start and arrive together (minimum-jerk profile)."""

    def __init__(self, start, goal, duration: float, label: str = "Move"):
        self.a = np.asarray(start, dtype=float).copy()
        self.b = np.asarray(goal, dtype=float).copy()
        self.duration = max(float(duration), 1e-3)
        self.label = label

    def sample(self, t):
        return self.a + min_jerk(t / self.duration) * (self.b - self.a)


class Hold(Segment):
    def __init__(self, pose, duration: float, label: str = "Wait"):
        self.pose = np.asarray(pose, dtype=float).copy()
        self.duration = float(duration)
        self.label = label

    def sample(self, t):
        return self.pose


class LineMove(Segment):
    """Tool centre travels a straight line; pitch kept as close as possible
    to ``pitch`` (falls back to the nearest reachable angle).

    Timing: each path step gets the time its Cartesian length needs at
    ``speed`` OR the time its largest joint change needs at
    ``max_joint_speed`` (whichever is longer), so no joint ever exceeds the
    joint speed limit, even where the arm has to re-angle the gripper near
    the edge of its reach. The whole path is then eased in/out (min-jerk)."""

    PITCH_STEP = math.radians(0.25)     # fine fallback search -> smooth pitch changes

    def __init__(self, start_q, p0, p1, gripper: float, speed: float, pitch: float = K.PITCH_DOWN,
                 limits=K.DEFAULT_LIMITS, label: str = "Line", strict_pitch: bool = False,
                 max_joint_speed: float = 1.0):
        p0 = np.asarray(p0, dtype=float)
        p1 = np.asarray(p1, dtype=float)
        dist = float(np.linalg.norm(p1 - p0))
        self.label = label
        seed = np.asarray(start_q[:4], dtype=float)
        pitch0 = K.fk(seed)[1]
        n = max(8, int(dist / 0.002), int(abs(pitch - pitch0) / 0.02))
        qs = [seed.copy()]
        for i in range(1, n + 1):
            p = p0 + (i / n) * (p1 - p0)
            pi = pitch0 + (i / n) * (pitch - pitch0)       # blend the tool angle along the path
            sol = (K.ik(p, pi, limits, seed) if strict_pitch else
                   K.ik_auto_pitch(p, pi, limits, seed, step=self.PITCH_STEP))
            if not sol.ok:
                raise PlanError(f"{label}: path leaves the reachable workspace at "
                                f"({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}).")
            if np.max(np.abs(sol.q - seed)) > 0.35:
                raise PlanError(f"{label}: path needs a sudden joint flip; choose another route.")
            seed = sol.q
            qs.append(sol.q.copy())
        # Round off corners in the joint path (e.g. where the gripper starts to
        # re-angle near the edge of reach): a corner is an instant change of
        # joint velocity, i.e. a jerk. Endpoints stay exact.
        self.qs = smooth_path(np.array(qs), 9)
        self.n = n
        self.gripper = float(gripper)
        # Time cost of each step. Cartesian part: average speed = ``speed``
        # (as before). Joint part: min-jerk peaks at 1.875x the average, so
        # budget for that peak staying under ``max_joint_speed``. The cost
        # profile is widened then smoothed so the speed also changes gently.
        dq = np.max(np.abs(np.diff(self.qs, axis=0)), axis=1)
        dp = dist / n
        cost = np.maximum(dp / max(speed, 1e-3), 1.875 * dq / max(max_joint_speed, 1e-3))
        cost = _box(_max_filter(cost, 9), 9)
        self.cum = np.concatenate([[0.0], np.cumsum(cost)])
        self.duration = max(float(self.cum[-1]), 0.5)
        # Final pass in the time domain: sample the motion at 100 Hz and
        # low-pass it (~0.25 s triangular window), holding still briefly at both
        # ends. This caps joint acceleration everywhere along the line; start
        # and end poses stay exact and peak speeds can only go down.
        dt = 0.01
        hold = 6
        raw = np.array([self._raw(t) for t in np.arange(0.0, self.duration + 1e-9, dt)])
        raw = np.concatenate([np.repeat(raw[:1], hold, axis=0), raw, np.repeat(raw[-1:], hold, axis=0)])
        self.tq = np.arange(len(raw)) * dt
        self.qq = smooth_path(raw, 13)
        self.duration = float(self.tq[-1])

    def sample(self, t):
        t = min(max(t, 0.0), self.duration)
        i = min(int(t / 0.01), len(self.tq) - 2)
        f = (t - self.tq[i]) / 0.01
        q = self.qq[i] + min(max(f, 0.0), 1.0) * (self.qq[i + 1] - self.qq[i])
        return np.array([*q, self.gripper])

    def _raw(self, t):
        u = min_jerk(t / self.duration) * self.cum[-1]
        i = int(np.searchsorted(self.cum, u, side="right")) - 1
        i = max(0, min(i, self.n - 1))
        span = self.cum[i + 1] - self.cum[i]
        f = 0.0 if span <= 1e-12 else min(max((u - self.cum[i]) / span, 0.0), 1.0)
        q = self.qs[i] + f * (self.qs[i + 1] - self.qs[i])
        return q


class SampledPath(Segment):
    """Plays back timestamped 5-vectors with linear interpolation."""

    def __init__(self, times, poses, label: str = "Playback"):
        self.t = np.asarray(times, dtype=float) - float(times[0])
        self.q = np.asarray(poses, dtype=float)
        self.duration = float(self.t[-1])
        self.label = label

    def sample(self, t):
        t = min(max(t, 0.0), self.duration)
        i = int(np.searchsorted(self.t, t, side="right")) - 1
        i = max(0, min(i, len(self.t) - 2))
        span = max(self.t[i + 1] - self.t[i], 1e-9)
        f = (t - self.t[i]) / span
        return self.q[i] + f * (self.q[i + 1] - self.q[i])


def _box(a: np.ndarray, w: int) -> np.ndarray:
    """Moving average along axis 0, edges padded with the end values."""
    if len(a) < 3 or w < 2:
        return a.copy()
    h = w // 2
    pad = np.concatenate([np.repeat(a[:1], h, axis=0), a, np.repeat(a[-1:], h, axis=0)])
    c = np.cumsum(np.concatenate([np.zeros_like(a[:1]), pad]), axis=0)
    return (c[w:] - c[:-w])[: len(a)] / w if len(c) - w >= len(a) else a.copy()


def _max_filter(a: np.ndarray, w: int) -> np.ndarray:
    h = w // 2
    return np.array([a[max(0, i - h): i + h + 1].max() for i in range(len(a))])


def smooth_path(qs: np.ndarray, w: int = 9) -> np.ndarray:
    """Two box passes (= triangular filter) over a sampled joint path, first and
    last pose kept exactly."""
    if len(qs) < 5:
        return qs
    out = _box(_box(qs, w), w)
    out[0], out[-1] = qs[0], qs[-1]
    return out


def joint_move_time(a, b, max_speed: float, min_time: float, gripper_speed: float = 0.027) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    arm = float(np.max(np.abs(b[:4] - a[:4]))) / max(max_speed, 1e-3)
    grip = abs(float(b[4] - a[4])) / gripper_speed
    # Minimum-jerk peak speed is 1.875x the average, so stretch accordingly.
    return max(min_time, 1.875 * max(arm, grip))


def clamp_pose(pose, limits) -> np.ndarray:
    return np.array([min(max(v, lo), hi) for v, (lo, hi) in zip(pose, limits)], dtype=float)


def wrap_to_limits(q1: float, lo: float, hi: float) -> float:
    """Keep a base angle inside its range (equivalent angle if possible)."""
    for k in (0, 1, -1):
        v = q1 + 2 * math.pi * k
        if lo <= v <= hi:
            return v
    return min(max(q1, lo), hi)
