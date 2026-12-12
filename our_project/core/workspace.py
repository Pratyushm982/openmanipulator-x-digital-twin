"""Workspace analysis using the closed-form kinematics (fast, no MuJoCo state)."""
from __future__ import annotations

import numpy as np

from our_project.core import kinematics as K


def sample_cloud(n: int = 6000, limits=K.DEFAULT_LIMITS, seed: int = 42, z_min: float = 0.0) -> np.ndarray:
    """Random joint-limit samples -> tool positions (arm frame). Points below
    the table (z < z_min) are dropped since they would be in collision."""
    rng = np.random.default_rng(seed)
    lim = np.asarray(limits, dtype=float)
    Q = rng.uniform(lim[:, 0], lim[:, 1], size=(n * 2, 4))
    pts = K.fk_batch(Q)
    pts = pts[pts[:, 2] >= z_min]
    return pts[:n]


def max_reach(limits=K.DEFAULT_LIMITS, n: int = 70) -> float:
    """Largest horizontal distance from the base axis the tool centre can get
    to while staying above the table (any gripper angle, any height). The base
    turns +-180 deg, so the full reach is a disc of this radius."""
    lim = np.asarray(limits, dtype=float)
    g = [np.linspace(lo, hi, n) for lo, hi in lim[1:4]]
    q2, q3, q4 = (a.ravel() for a in np.meshgrid(*g, indexing="ij"))
    pts = K.fk_batch(np.stack([np.zeros_like(q2), q2, q3, q4], axis=1))
    pts = pts[pts[:, 2] >= 0.0]
    return float(np.max(np.abs(pts[:, 0] - K.BASE_X)))


def describe_reach(p_local) -> str:
    down = K.ik(p_local, K.PITCH_DOWN).ok
    if down:
        return "Reachable top-down (pick/place OK)"
    sol = K.ik_auto_pitch(p_local)
    if sol.ok:
        return f"Reachable at {np.degrees(sol.pitch):.0f} deg gripper pitch (not top-down)"
    return "Outside the reachable workspace"
