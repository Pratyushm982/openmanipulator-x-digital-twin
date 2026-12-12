"""DYNAMIXEL link against the mock bus (no physical arm involved)."""
import dataclasses
import math

import numpy as np
import pytest

from our_project.backends import dynamixel as DX
from our_project.backends.mock_dxl import MockBus
from our_project.core.config import load_config

POSE = np.array([0.3, -0.5, 0.4, 1.0, 0.0])


def _cfg(motors=None):
    cfg = load_config()
    if motors:
        cfg.joints = [dataclasses.replace(j, motor=motors.get(j.key, j.motor)) for j in cfg.joints]
    return cfg


def _link(cfg=None, **bus_kw):
    cfg = cfg or _cfg()
    bus = MockBus(cfg, start_pose=POSE, realtime=False, **bus_kw)
    link = DX.HardwareLink(cfg, bus_factory=lambda: bus)
    return link, bus


@pytest.fixture
def link_bus():
    link, bus = _link()
    assert link.connect("MOCK")
    link._stop_thread()          # drive I/O by hand for determinism
    yield link, bus
    link.disconnect()


def test_tick_conversions_roundtrip():
    for rad in np.linspace(-3.0, 3.0, 25):
        for d in (1, -1):
            t = DX.rad_to_tick(rad, d, 0.1)
            assert abs(DX.tick_to_rad(t, d, 0.1) - rad) < 2 * math.pi / 4096
    assert DX.rad_to_tick(0.0) == 2048
    assert DX.gripper_to_tick(-0.010, -0.010, 0.010, 1424, 3077) == 1424
    assert DX.gripper_to_tick(0.050, -0.010, 0.010, 1424, 3077) == 3077   # clamped
    assert abs(DX.tick_to_gripper(2250, -0.010, 0.010, 1424, 3077) - 0.0) < 2e-4


def test_connect_reads_pose_and_keeps_torque_off(link_bus):
    link, bus = link_bus
    assert link.connected and not link.torque_on
    assert np.allclose(link.present()[:4], POSE[:4], atol=2e-3)
    assert all(m.reg[DX.ADDR_TORQUE_ENABLE] == 0 for m in bus.motors.values())


def test_reference_gains_and_profiles_applied(link_bus):
    link, bus = link_bus
    hw = link.hwc
    for j in link.joints:
        r = bus.motors[j.dxl_id].reg
        if j.is_gripper:
            continue
        assert r[DX.ADDR_POSITION_P_GAIN] == hw["position_p_gain"]
        assert r[DX.ADDR_POSITION_D_GAIN] == hw["position_d_gain"]
        assert r[DX.ADDR_PROFILE_VELOCITY] == hw["profile_velocity"]


def test_xm430_gripper_uses_current_based_position(link_bus):
    link, bus = link_bus
    g = bus.motors[15].reg
    assert g[DX.ADDR_OPERATING_MODE] == DX.MODE_CURRENT_BASED_POSITION
    assert g[102] == link.hwc["gripper_goal_current"]


def test_wrong_motor_model_refuses_to_connect():
    link, bus = _link(wrong_model=1200)   # joint3 reports a different model number than the XM430 in the config
    assert not link.connect("MOCK")
    assert "mismatch" in link.status


def test_missing_motor_refuses_to_connect():
    link, _ = _link(missing=(13,))
    assert not link.connect("MOCK")
    assert "13" in link.status


def test_torque_on_does_not_move(link_bus):
    link, bus = link_bus
    before = {i: m.reg[DX.ADDR_PRESENT_POSITION] for i, m in bus.motors.items()}
    measured = link.enable_torque()
    assert measured is not None and link.torque_on
    for _ in range(10):
        bus.tick(0.05)
        link.step_io()
    after = {i: m.reg[DX.ADDR_PRESENT_POSITION] for i, m in bus.motors.items()}
    assert before == after


def test_goal_streaming_skips_unchanged(link_bus):
    link, bus = link_bus
    link.enable_torque()
    target = POSE + [0.2, 0.1, -0.1, 0.0, 0.005]
    link.set_goal(target)
    link.step_io()
    n = bus.sync_writes
    for _ in range(20):
        link.step_io()                       # same goal: nothing re-sent
    assert bus.sync_writes == n
    for _ in range(80):
        bus.tick(0.05)
        link.step_io()
    assert np.allclose(link.present()[:4], target[:4], atol=3e-3)


def test_goals_are_clamped_to_limits(link_bus):
    link, bus = link_bus
    link.enable_torque()
    link.set_goal([0, 3.0, 0, 0, 0])          # shoulder limit is 1.5 rad
    link.step_io()
    assert bus.motors[12].reg[DX.ADDR_GOAL_POSITION] == DX.rad_to_tick(1.5)


def test_estop_removes_torque(link_bus):
    link, bus = link_bus
    link.enable_torque()
    link.estop()
    assert not link.torque_on
    assert all(m.reg[DX.ADDR_TORQUE_ENABLE] == 0 for m in bus.motors.values())
    link.set_goal(POSE + 0.3)
    n = bus.sync_writes
    link.step_io()
    assert bus.sync_writes == n               # nothing streamed while torque is off


def test_overload_is_reported_not_auto_recovered(link_bus):
    link, bus = link_bus
    link.enable_torque()
    bus.trip_overload(12)
    errs = link.poll_errors()
    assert errs == {12: 32}
    assert "Overload" in link.status
    assert bus.motors[12].reboots == 0        # no automatic reboot
    assert link.enable_torque() is None       # refuses to energise with an active fault
    assert link.recover(12)
    m = bus.motors[12]
    assert m.reboots == 1 and m.reg[DX.ADDR_HARDWARE_ERROR] == 0
    assert m.reg[DX.ADDR_POSITION_D_GAIN] == link.hwc["position_d_gain"]   # RAM gains restored
    assert m.reg[DX.ADDR_GOAL_POSITION] == m.reg[DX.ADDR_PRESENT_POSITION]  # no jump


def test_eeprom_limits_are_intersected():
    cfg = _cfg()
    bus = MockBus(cfg, start_pose=POSE, realtime=False)
    bus.motors[11].reg[DX.ADDR_MIN_POSITION_LIMIT] = DX.rad_to_tick(-1.0)
    bus.motors[11].reg[DX.ADDR_MAX_POSITION_LIMIT] = DX.rad_to_tick(1.0)
    link = DX.HardwareLink(cfg, bus_factory=lambda: bus)
    assert link.connect("MOCK")
    link._stop_thread()
    lo, hi = link.joints[0].limits
    assert abs(lo + 1.0) < 2e-3 and abs(hi - 1.0) < 2e-3
    link.disconnect()


def test_io_thread_runs():
    import time
    link, bus = _link()
    bus.realtime = True
    assert link.connect("MOCK")
    time.sleep(0.4)
    assert link.state.loop_hz > 10
    link.disconnect()
    assert not link.connected
