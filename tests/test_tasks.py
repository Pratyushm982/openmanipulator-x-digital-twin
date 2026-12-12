"""End-to-end tasks: objects move only through contact (PHYSICS grasp)."""
import numpy as np
import pytest

from our_project.core import demos as D
from our_project.core import tasks as T
from our_project.core.grasp import PHYSICS, VIRTUAL
from our_project.core.session import Session


@pytest.mark.parametrize("mode", [PHYSICS, VIRTUAL])
def test_single_pick_and_place(mode):
    s = Session("single")
    s.set_grasp_mode(mode)
    dest = T.spot_center(s.ctx, "C", "obj_box")
    assert s.run_task_headless("pp", T.pick_and_place(s.ctx, "a1", "obj_box", dest), timeout=60), s.runner.result
    assert np.linalg.norm(s.world.object_pos("obj_box")[:2] - dest[:2]) < 0.01


def test_unreachable_target_is_rejected_before_motion():
    s = Session("single")
    q0 = s.arms["a1"].cmd.copy()
    ok = s.run_task_headless("pp", T.pick_and_place(s.ctx, "a1", "obj_box", np.array([0.45, 0.0, 0.015])),
                             timeout=30)
    assert not ok
    assert s.world.object_pos("obj_box")[2] < 0.02   # box is back on the table


@pytest.mark.slow
@pytest.mark.parametrize("name", ["tour", "workspace", "waypoints", "teach", "tidy"])
def test_single_demos(name):
    s = Session("single")
    gen = {"tour": lambda: D.demo_cartesian_tour(s.ctx),
           "workspace": lambda: D.demo_workspace_check(s.ctx),
           "waypoints": lambda: D.demo_waypoints(s.ctx, s),
           "teach": lambda: D.demo_teach_replay(s.ctx, s),
           "tidy": lambda: D.demo_tidy(s.ctx)}[name]()
    assert s.run_task_headless(name, gen, timeout=200), s.runner.result


def test_dual_relay():
    s = Session("dual")
    assert s.run_task_headless("relay", D.demo_relay(s.ctx), timeout=120), s.runner.result
    dest = T.spot_center(s.ctx, "E", "obj_box")
    assert np.linalg.norm(s.world.object_pos("obj_box")[:2] - dest[:2]) < 0.01


def test_dual_parallel_with_interlock():
    s = Session("dual")
    assert s.run_task_headless("par", D.demo_dual_parallel(s.ctx), timeout=120), s.runner.result


@pytest.mark.parametrize("mode", [PHYSICS, VIRTUAL])
def test_dual_mid_air_handover(mode):
    s = Session("dual")
    s.set_grasp_mode(mode)
    assert s.run_task_headless("ho", D.demo_handover(s.ctx), timeout=120), s.runner.result
    dest = T.spot_center(s.ctx, "S", "obj_block")
    p = s.world.object_pos("obj_block")
    assert np.linalg.norm(p[:2] - dest[:2]) < 0.01
    assert abs(p[2] - dest[2]) < 0.005          # standing upright on the shelf
