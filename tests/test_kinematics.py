"""Closed-form FK/IK against the MuJoCo model (the model is the reference)."""
import math

import mujoco
import numpy as np
import pytest

from our_project.backends.sim import SimWorld
from our_project.core import kinematics as K
from our_project.core.config import ASSETS, load_config

RNG = np.random.default_rng(7)


@pytest.fixture(scope="module")
def world():
    return SimWorld(ASSETS / "scene_single.xml")


def _set_q(world, q):
    io = world.arms["a1"]
    for a, v in zip(io.qadr[:4], q):
        world.data.qpos[a] = v
    mujoco.mj_forward(world.model, world.data)
    return io


def test_fk_matches_mujoco(world):
    lim = load_config().arm_limits
    for _ in range(200):
        q = [RNG.uniform(lo, hi) for lo, hi in lim]
        io = _set_q(world, q)
        p, pitch = K.fk(q)
        assert np.allclose(io.tcp_world(), p, atol=1e-4), q
        assert math.isclose(pitch, q[1] + q[2] + q[3], abs_tol=1e-9)


def test_ik_roundtrip():
    lim = load_config().arm_limits
    hits = 0
    for _ in range(300):
        q = np.array([RNG.uniform(lo, hi) for lo, hi in lim])
        p, pitch = K.fk(q)
        sol = K.ik(p, pitch, lim, q)
        if not sol.ok:
            continue
        hits += 1
        p2, pitch2 = K.fk(sol.q)
        assert np.allclose(p, p2, atol=1e-6)
        assert math.isclose(pitch, pitch2, abs_tol=1e-6)
    assert hits > 250   # nearly every sampled reachable pose must solve


def test_top_down_reach_envelope():
    lim = load_config().arm_limits
    assert K.ik((0.20, 0.0, 0.03), K.PITCH_DOWN, lim).ok
    assert K.ik((0.12, 0.0, 0.10), K.PITCH_DOWN, lim).ok
    assert not K.ik((0.40, 0.0, 0.03), K.PITCH_DOWN, lim).ok   # beyond max reach
