"""Joint-speed limits (motor safety) and the full RESET button."""
import numpy as np

from our_project.core import tasks as TK
from our_project.core.session import Session


def _peak_joint_speed(s: Session, gen, dt=1 / 60, timeout=120.0) -> float:
    arm = s.arms["a1"]
    s.runner.start("pp", gen)
    prev, peak, t = arm.cmd.copy(), 0.0, 0.0
    while s.runner.running and t < timeout:
        s.step(dt)
        t += dt
        peak = max(peak, float(np.max(np.abs(arm.cmd[:4] - prev[:4]))) / dt)
        prev = arm.cmd.copy()
    assert s.runner.ok, s.runner.result
    return peak


def test_no_joint_exceeds_speed_limit_in_pick_and_place():
    s = Session("single")
    limit = s.cfg.motion["max_joint_speed"]
    gen = TK.pick_and_place(s.ctx, "a1", "obj_box", TK.spot_center(s.ctx, "C", "obj_box"))
    assert _peak_joint_speed(s, gen) <= limit * 1.03


def test_hardware_speed_scale_slows_every_motion():
    s = Session("single")
    s.set_speed_scale(0.5)
    limit = s.cfg.motion["max_joint_speed"]
    gen = TK.pick_and_place(s.ctx, "a1", "obj_box", TK.spot_center(s.ctx, "C", "obj_box"))
    assert _peak_joint_speed(s, gen, timeout=200) <= 0.5 * limit * 1.03
    arm = s.arms["a1"]
    arm.speed = 2.0                                # Teach page 2x ...
    assert arm.effective_speed == 0.5              # ... does not speed up tasks
    arm.owner = "playback"
    assert arm.effective_speed == 0.5              # and playback is capped at 1x * 0.5 with motors attached


def test_full_reset_puts_objects_and_arms_back():
    s = Session("single")
    s.run_task_headless("pp", TK.pick_and_place(s.ctx, "a1", "obj_box", TK.spot_center(s.ctx, "C", "obj_box")))
    s.estop()
    s.full_reset()
    arm = s.arms["a1"]
    assert not arm.estopped and not arm.busy
    assert np.allclose(arm.measured(), s.cfg.poses["home"], atol=1e-3)
    box = s.world.objects["obj_box"]
    assert np.allclose(s.world.object_pos("obj_box"), box.home_pos, atol=1e-3)
    s.run_headless(0.5)                            # nothing jumps or falls after the reset
    assert np.allclose(s.world.object_pos("obj_box")[:2], box.home_pos[:2], atol=2e-3)
