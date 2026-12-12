"""Smooth motion, arm-vs-arm contact, nudge angle and occupied destinations."""
import math

import numpy as np
import pytest

from our_project.core import demos as D
from our_project.core import tasks as TK
from our_project.core.session import Session


def _peak_cmd_accel(s, arm, frames, action=None, dt=1 / 60):
    prev, prev_v, peak = arm.cmd.copy(), None, 0.0
    for k in range(frames):
        if action:
            action(k)
        s.step(dt)
        v = (arm.cmd - prev) / dt
        if prev_v is not None:
            peak = max(peak, float(np.max(np.abs(v[:4] - prev_v[:4]))) / dt)
        prev, prev_v = arm.cmd.copy(), v
    return peak


def test_manual_sliders_and_playback_are_acceleration_limited():
    s = Session("single")
    arm = s.arms["a1"]
    s.recorder.start(s.world.sim_time)

    def drag(k):                      # slider grabbed and thrown to new values, like a user
        if k == 5:
            arm.set_target(0, 0.8)
        if k == 150:
            arm.set_target(1, -0.2)
    manual = _peak_cmd_accel(s, arm, 300, drag)
    s.recorder.stop()
    assert manual <= s.cfg.motion["manual_accel"] * 2.5      # was ~54 rad/s^2 before (instant start/stop)
    arm.run(s.recorder.playback_segments(arm), owner="playback")
    assert _peak_cmd_accel(s, arm, 60 * 10) < 5.0


def test_arms_collide_with_each_other_but_not_themselves():
    s = Session("dual")
    m = s.world.model
    a1, a2 = m.geom("a1/link5_col").id, m.geom("a2/pad_l").id
    assert (m.geom_contype[a1] & m.geom_conaffinity[a2]) or (m.geom_contype[a2] & m.geom_conaffinity[a1])
    own = m.geom("a1/link3_col").id
    assert not (m.geom_contype[a1] & m.geom_conaffinity[own]) and not (m.geom_contype[own] & m.geom_conaffinity[a1])
    b1, b2 = m.geom_bodyid[a1], m.geom_bodyid[a2]
    assert (m.body_contype[b1] & m.body_conaffinity[b2]) or (m.body_contype[b2] & m.body_conaffinity[b1])


@pytest.mark.slow
def test_mid_air_handover_without_arm_contact():
    s = Session("dual")
    s.runner.start("ho", D.demo_handover(s.ctx))
    touches = 0
    t = 0.0
    while s.runner.running and t < 120:
        s.step(1 / 60)
        t += 1 / 60
        touches += bool(s.world.arm_contacts())
    assert s.runner.ok, s.runner.result
    assert touches == 0


def test_nudge_keeps_the_gripper_angle():
    s = Session("single")
    arm = s.arms["a1"]
    ok, _ = arm.move_to_xyz([0.20, 0.0, 0.12], 0.0)           # "Level"
    assert ok
    s.run_headless(4)
    for d in ([0.01, 0, 0], [0, 0.01, 0], [0, 0, -0.01]):
        ok, _ = arm.move_to_xyz(arm.tcp_world() + d, straight=True, keep_pitch=True)
        assert ok
        s.run_headless(2.5)
        assert abs(math.degrees(arm.tcp_local()[1])) < 2.0


def test_occupied_destination_is_refused_before_picking():
    s = Session("single")
    ball0 = s.world.object_pos("obj_ball").copy()
    ok = s.run_task_headless("x", TK.pick_and_place(s.ctx, "a1", "obj_ball", TK.spot_center(s.ctx, "A", "obj_ball")))
    assert not ok and "taken" in s.runner.result
    assert np.allclose(s.world.object_pos("obj_ball"), ball0, atol=1e-3)     # never picked up
