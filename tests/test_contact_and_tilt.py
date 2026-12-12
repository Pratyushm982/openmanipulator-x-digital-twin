"""Sliders stop at physical contact (no leap when freed) and tilted-gripper picks."""
import math

import numpy as np

from our_project.backends.sim import radial_yaw
from our_project.core import tasks as TK
from our_project.core.session import Session


def _peak_speed(s, arm, seconds):
    peak, prev = np.zeros(4), arm.measured()
    for _ in range(int(seconds * 60)):
        s.step(1 / 60)
        q = arm.measured()
        peak = np.maximum(peak, np.abs(q[:4] - prev[:4]) * 60)
        prev = q
    return peak


def test_slider_stops_at_the_table_and_does_not_leap_when_freed():
    s = Session("single")
    arm = s.arms["a1"]
    arm.set_target(1, 1.5)                  # shoulder slider thrown far down ...
    arm.set_target(2, 0.6)
    arm.set_target(3, 1.5)                  # ... gripper ends up pressed on the table
    s.run_headless(6)
    assert arm.blocked_show[1] > 0
    q = arm.measured()
    assert abs(arm.targets[1] - q[1]) < s.cfg.motion["stall_error"]   # slider held at the contact, not at 1.5
    arm.set_target(2, -0.5)                 # lift the elbow: the shoulder is free again
    assert _peak_speed(s, arm, 4)[1] < 0.2  # no leap towards the old slider value


def test_task_stops_when_the_other_arm_is_in_the_way():
    s = Session("dual")
    a, b = s.arms["a1"], s.arms["a2"]
    b.set_target(1, 0.9)
    b.set_target(2, -0.6)
    s.run_headless(4)
    ok = s.run_task_headless("x", TK.move_pose(s.ctx, a, [0, 1.1, -0.6, 0.7, a.cmd[4]], "Reach"))
    assert not ok and "blocked by a collision" in s.runner.result
    b.set_target(1, -0.6)
    assert np.max(_peak_speed(s, a, 3)) < 0.4


def test_far_object_is_picked_with_a_tilted_gripper():
    s = Session("single")
    arm = s.arms["a1"]
    p = arm.to_world((0.012 + 0.34 * math.cos(0.4), 0.34 * math.sin(0.4), 0))
    p[2] = s.world.object_resting_z("obj_box") + 0.0005
    s.world.set_object_pose("obj_box", p, radial_yaw(p, arm.io.base_pos, arm.io.base_yaw))
    s.run_headless(0.5)
    dest = TK.spot_center(s.ctx, "C", "obj_box")
    pk, _, _ = TK.plan_pick_and_place(s.ctx, "a1", "obj_box", dest)
    assert pk.tilted                                       # beyond straight-down reach
    assert s.run_task_headless("pp", TK.pick_and_place(s.ctx, "a1", "obj_box", dest)), s.runner.result
    up = s.world.data.xmat[s.world.objects["obj_box"].body].reshape(3, 3)[:, 2]
    assert abs(up[2]) > 0.999                              # landed upright
    assert np.linalg.norm(s.world.object_pos("obj_box")[:2] - dest[:2]) < 0.005


def test_pick_zone_extends_past_straight_down_reach():
    s = Session("single")
    down, tilt = TK.pick_zone_radii(s.ctx, "a1", step=0.01)
    assert 0.20 <= down <= 0.25
    assert tilt >= 0.35
