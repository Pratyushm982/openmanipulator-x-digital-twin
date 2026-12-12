"""Closed-form kinematics for the OpenManipulator-X (4 rotary joints).

The arm is a base yaw (joint1) followed by a planar 3-link pitch chain
(joint2..joint4). That makes the reachable task space (x, y, z, pitch), where
pitch is the tool angle below horizontal:  pitch = q2 + q3 + q4.
    pitch = 0       -> gripper pointing horizontally outwards
    pitch = +pi/2   -> gripper pointing straight down (top grasp)

Geometry (metres, from ROBOTIS' official URDF; identical in our MJCF):
    joint1 axis at (0.012, 0, 0)        shoulder height 0.0595
    shoulder -> elbow   (0.024, 0.128)  (forward, up) in the link frame
    elbow    -> wrist   0.124
    wrist    -> tool    0.126           (centre of the finger pads)

Unlike the numerical DLS solver this is exact, instant and lets the caller
choose the gripper angle, which top-down grasping needs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

BASE_X = 0.012
SHOULDER_Z = 0.0595
L1X, L1Z = 0.024, 0.128
L1 = math.hypot(L1X, L1Z)
L1_OFFSET = math.atan2(L1X, L1Z)          # tilt of link 1 from vertical at q2 = 0
L2 = 0.124
L3 = 0.126

DEFAULT_LIMITS = ((-3.14159, 3.14159), (-1.5, 1.5), (-1.5, 1.4), (-1.7, 1.97))
PITCH_DOWN = math.pi / 2


@dataclass
class IKSolution:
    ok: bool
    q: np.ndarray            # 4 arm joints (rad)
    pitch: float             # tool pitch actually used
    message: str
    error: float = 0.0       # FK residual (m), sanity check


def _rot(theta: float, a: float, c: float):
    """Rotate planar vector (x=a, z=c) about +y by theta (MuJoCo convention)."""
    return a * math.cos(theta) + c * math.sin(theta), -a * math.sin(theta) + c * math.cos(theta)


def fk(q) -> tuple[np.ndarray, float]:
    """Tool-centre position (world, arm base frame) and pitch for 4 joints."""
    q1, q2, q3, q4 = (float(v) for v in q[:4])
    p1 = q2
    p2 = q2 + q3
    p3 = q2 + q3 + q4
    ax, az = _rot(p1, L1X, L1Z)
    bx, bz = _rot(p2, L2, 0.0)
    cx, cz = _rot(p3, L3, 0.0)
    r = ax + bx + cx
    z = SHOULDER_Z + az + bz + cz
    return np.array([BASE_X + r * math.cos(q1), r * math.sin(q1), z]), p3


def fk_batch(Q: np.ndarray) -> np.ndarray:
    """Vectorised tool positions for an (N, 4) array of joint vectors."""
    q1, q2, q3, q4 = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
    p2 = q2 + q3
    p3 = p2 + q4
    r = (L1X * np.cos(q2) + L1Z * np.sin(q2)) + L2 * np.cos(p2) + L3 * np.cos(p3)
    z = SHOULDER_Z + (-L1X * np.sin(q2) + L1Z * np.cos(q2)) - L2 * np.sin(p2) - L3 * np.sin(p3)
    return np.stack([BASE_X + r * np.cos(q1), r * np.sin(q1), z], axis=1)


def _within(q, limits, tol=1e-6):
    return all(lo - tol <= v <= hi + tol for v, (lo, hi) in zip(q, limits))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def ik(xyz, pitch: float = PITCH_DOWN, limits=DEFAULT_LIMITS, seed=None) -> IKSolution:
    """Exact IK for a tool position and pitch. Returns the in-limit branch
    closest to ``seed`` (elbow-up preferred when no seed is given)."""
    x, y, z = (float(v) for v in xyz)
    dx = x - BASE_X
    r = math.hypot(dx, y)
    q1_options = []
    if r < 1e-9:
        base = float(seed[0]) if seed is not None else 0.0
        q1_options.append((base, 0.0))
    else:
        yaw = math.atan2(y, dx)
        q1_options.append((yaw, r))                 # reach forwards
        q1_options.append((_wrap(yaw + math.pi), -r))  # reach over the top / behind
    candidates = []
    for q1, rr in q1_options:
        # Wrist point in the arm plane, relative to the shoulder.
        wx = rr - L3 * math.cos(pitch)
        wz = (z + L3 * math.sin(pitch)) - SHOULDER_Z
        # Two-link problem in (x, -z) so angles grow downwards like pitch does.
        tx, ty = wx, -wz
        d = (tx * tx + ty * ty - L1 * L1 - L2 * L2) / (2 * L1 * L2)
        if d > 1.0 + 1e-9 or d < -1.0 - 1e-9:
            continue
        d = max(-1.0, min(1.0, d))
        for sign in (+1.0, -1.0):                   # +1 = elbow up
            beta = sign * math.acos(d)
            alpha_a = math.atan2(ty, tx) - math.atan2(L2 * math.sin(beta), L1 + L2 * math.cos(beta))
            alpha_b = alpha_a + beta
            q2 = _wrap(alpha_a + math.pi / 2 - L1_OFFSET)
            q3 = _wrap(alpha_b - q2)
            q4 = _wrap(pitch - alpha_b)
            q = np.array([q1, q2, q3, q4])
            if _within(q, limits):
                candidates.append((q, sign))
    if not candidates:
        return IKSolution(False, np.zeros(4), pitch, "Unreachable at this gripper angle.")
    if seed is not None:
        s = np.asarray(seed[:4], dtype=float)
        best = min(candidates, key=lambda c: float(np.sum(np.abs(c[0] - s))))
    else:
        best = max(candidates, key=lambda c: c[1])  # elbow up
    q = best[0]
    pos, _ = fk(q)
    err = float(np.linalg.norm(pos - np.array([x, y, z])))
    return IKSolution(True, q, pitch, "Solved.", err)


def ik_auto_pitch(xyz, preferred: float = PITCH_DOWN, limits=DEFAULT_LIMITS, seed=None,
                  min_pitch: float = -0.6, step: float = math.radians(2.5)) -> IKSolution:
    """Try the preferred pitch first, then progressively shallower/steeper
    angles. Useful for 'move the gripper here, any sensible angle'."""
    sol = ik(xyz, preferred, limits, seed)
    if sol.ok:
        return sol
    n = int((preferred - min_pitch) / step) + 1
    for k in range(1, n + 1):
        for p in (preferred - k * step, preferred + k * step):
            if p < min_pitch or p > math.pi * 0.75:
                continue
            sol = ik(xyz, p, limits, seed)
            if sol.ok:
                sol.message = f"Solved at {math.degrees(p):.0f} deg pitch (preferred angle unreachable)."
                return sol
    return IKSolution(False, np.zeros(4), preferred, "Target outside the reachable workspace.")
