"""Scene sanity and grasp quality in the MuJoCo scenes."""
import time

import numpy as np
import pytest

from our_project.core import tasks as T
from our_project.core.grasp import PHYSICS
from our_project.core.session import Session


def _robot_contacts(world):
    m, d = world.model, world.data
    out = []
    for c in d.contact[:d.ncon]:
        names = (m.geom(c.geom1).name, m.geom(c.geom2).name)
        if not any(n.startswith("obj_") or n in ("table_top", "floor", "shelf") for n in names):
            out.append(names)
    return out


@pytest.mark.parametrize("scene", ["single", "dual"])
def test_scene_at_rest(scene):
    s = Session(scene)
    start = {n: s.world.object_pos(n) for n in s.world.objects}
    bases = {k: a.io.base_pos.copy() for k, a in s.arms.items()}
    s.run_headless(2.0)
    assert _robot_contacts(s.world) == []
    for n, p in start.items():
        assert np.linalg.norm(s.world.object_pos(n) - p) < 1e-3, n
    for k, a in s.arms.items():
        assert np.allclose(a.io.read()[:4], s.cfg.poses["home"][:4], atol=0.02), k


def test_simulation_faster_than_realtime():
    s = Session("single")
    t0 = time.perf_counter()
    s.run_headless(3.0)
    wall = time.perf_counter() - t0
    assert wall < 3.0, f"3 s of sim took {wall:.2f} s"


@pytest.mark.parametrize("obj", ["obj_box", "obj_ball"])
def test_physics_grasp_holds(obj):
    s = Session("single")
    s.set_grasp_mode(PHYSICS)
    assert s.run_task_headless("pick", T.pick(s.ctx, "a1", obj), timeout=30), s.runner.result
    rel0 = s.world.object_pos(obj) - s.arms["a1"].tcp_world()
    s.run_headless(5.0)
    rel1 = s.world.object_pos(obj) - s.arms["a1"].tcp_world()
    assert s.grasp["a1"].held == obj
    assert np.linalg.norm(rel1 - rel0) < 0.002      # < 2 mm slip in 5 s
