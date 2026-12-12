"""DYNAMIXEL hardware link (U2D2 + Power Hub, Protocol 2.0).

Design adapted from the open-source openmanipulator-x-full-control project
(MIT License, Copyright (c) 2026 Vedant), class HardwareLink. Key behaviour:

* one serial port shared by several threads -> every bus access holds io_lock
* batched GroupSyncRead / GroupSyncWrite on a dedicated I/O thread (~30 Hz)
* goal positions that did not change are NOT re-sent (re-sending restarts the
  servo's profile generator and makes loaded joints buzz)
* read present positions before torque-on, so enabling torque never moves
* position P/I/D 800/0/1000 and profile velocity/acceleration 70/40 on the arm
  joints; gains live in RAM and are re-applied after a reboot
* EEPROM position limits are read and intersected with the software limits
* hardware errors (overload, overheating, ...) are polled at ~1 Hz

Changes made in this project, on purpose:

* all five joints are XM430-W350-T (config/openx_arm.json); the gripper runs
  current-based position mode, so its goal current limits the squeeze.
* a motor that trips a hardware error is NOT rebooted automatically: the
  error is reported and recover(id) must be called explicitly (the GUI asks
  the operator first), because a reboot re-energises a joint that may be
  jammed against something.
* the bus is an injectable interface, so the exact same code runs against
  MockBus (backends/mock_dxl.py) in tests.

Status: tested against the mock bus; not yet run on a physical arm.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

TICKS_PER_REV = 4096
CENTER_TICK = 2048

# Control-table addresses (Protocol 2.0), XM430-W350.
ADDR_OPERATING_MODE = 11
ADDR_MAX_POSITION_LIMIT = 48
ADDR_MIN_POSITION_LIMIT = 52
ADDR_TORQUE_ENABLE = 64
ADDR_HARDWARE_ERROR = 70
ADDR_POSITION_D_GAIN = 80
ADDR_POSITION_I_GAIN = 82
ADDR_POSITION_P_GAIN = 84
ADDR_PROFILE_ACCELERATION = 108
ADDR_PROFILE_VELOCITY = 112
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_POSITION = 132

MODE_POSITION = 3
MODE_CURRENT_BASED_POSITION = 5


@dataclass(frozen=True)
class MotorModel:
    name: str
    model_number: int
    stall_torque_nm: float          # at 12 V, datasheet
    addr_current_limit: int = 38
    addr_goal_current: int = 102
    addr_present_current: int = 126


MOTOR_MODELS = {
    "XM430-W350-T": MotorModel("XM430-W350-T", 1020, 4.1),
}

HW_ERROR_BITS = {0: "Input voltage", 2: "Overheating", 3: "Motor encoder", 4: "Electrical shock", 5: "Overload"}


def decode_hw_error(err: int) -> str:
    names = [n for bit, n in HW_ERROR_BITS.items() if err & (1 << bit)]
    return "+".join(names) if names else f"0x{err:02x}"


# --- unit conversion ---------------------------------------------------------------

def rad_to_tick(rad: float, direction: int = 1, offset: float = 0.0) -> int:
    tick = round(CENTER_TICK + direction * (rad - offset) * TICKS_PER_REV / (2 * math.pi))
    return max(0, min(TICKS_PER_REV - 1, tick))


def tick_to_rad(tick: int, direction: int = 1, offset: float = 0.0) -> float:
    return direction * (tick - CENTER_TICK) * 2 * math.pi / TICKS_PER_REV + offset


def gripper_to_tick(m: float, m_closed: float, m_open: float, t_closed: int, t_open: int) -> int:
    frac = 0.0 if m_open == m_closed else (m - m_closed) / (m_open - m_closed)
    frac = max(0.0, min(1.0, frac))
    return max(0, min(TICKS_PER_REV - 1, round(t_closed + frac * (t_open - t_closed))))


def tick_to_gripper(tick: int, m_closed: float, m_open: float, t_closed: int, t_open: int) -> float:
    frac = 0.0 if t_open == t_closed else (tick - t_closed) / (t_open - t_closed)
    frac = max(0.0, min(1.0, frac))
    return m_closed + frac * (m_open - m_closed)


# --- bus interface -------------------------------------------------------------------

class DxlBus(Protocol):
    """Minimal Protocol-2.0 bus. Every method returns None/False on failure
    instead of raising, like the reference (hardware must never crash the UI)."""

    def open(self, port: str, baud: int) -> bool: ...
    def close(self) -> None: ...
    def ping(self, dxl_id: int) -> int | None: ...          # model number
    def read(self, dxl_id: int, addr: int, size: int) -> int | None: ...
    def write(self, dxl_id: int, addr: int, size: int, value: int) -> bool: ...
    def sync_read(self, addr: int, size: int, ids: list[int]) -> dict[int, int] | None: ...
    def sync_write(self, addr: int, size: int, values: dict[int, int]) -> bool: ...
    def reboot(self, dxl_id: int) -> bool: ...


class SdkBus:
    """DxlBus over the official dynamixel_sdk (U2D2)."""

    def __init__(self):
        self.port = None
        self.packet = None

    def open(self, port: str, baud: int) -> bool:
        from dynamixel_sdk import PacketHandler, PortHandler
        self.port = PortHandler(port)
        self.packet = PacketHandler(2.0)
        if not self.port.openPort():
            return False
        if not self.port.setBaudRate(baud):
            self.port.closePort()
            return False
        return True

    def close(self) -> None:
        if self.port is not None:
            self.port.closePort()

    def ping(self, dxl_id):
        model, res, err = self.packet.ping(self.port, dxl_id)
        return model if res == 0 else None

    def read(self, dxl_id, addr, size):
        fn = {1: self.packet.read1ByteTxRx, 2: self.packet.read2ByteTxRx, 4: self.packet.read4ByteTxRx}[size]
        val, res, err = fn(self.port, dxl_id, addr)
        return val if res == 0 else None

    def write(self, dxl_id, addr, size, value):
        fn = {1: self.packet.write1ByteTxRx, 2: self.packet.write2ByteTxRx, 4: self.packet.write4ByteTxRx}[size]
        res, err = fn(self.port, dxl_id, addr, int(value))
        return res == 0 and err == 0

    def sync_read(self, addr, size, ids):
        from dynamixel_sdk import GroupSyncRead
        reader = GroupSyncRead(self.port, self.packet, addr, size)
        for i in ids:
            reader.addParam(i)
        if reader.txRxPacket() != 0:
            return None
        out = {i: reader.getData(i, addr, size) & 0xFFFFFFFF for i in ids if reader.isAvailable(i, addr, size)}
        return out or None

    def sync_write(self, addr, size, values):
        from dynamixel_sdk import DXL_HIBYTE, DXL_HIWORD, DXL_LOBYTE, DXL_LOWORD, GroupSyncWrite
        writer = GroupSyncWrite(self.port, self.packet, addr, size)
        for i, v in values.items():
            v = int(v)
            writer.addParam(i, [DXL_LOBYTE(DXL_LOWORD(v)), DXL_HIBYTE(DXL_LOWORD(v)),
                                DXL_LOBYTE(DXL_HIWORD(v)), DXL_HIBYTE(DXL_HIWORD(v))][:size])
        ok = writer.txPacket() == 0
        writer.clearParam()
        return ok

    def reboot(self, dxl_id):
        res, err = self.packet.reboot(self.port, dxl_id)
        return res == 0


# --- hardware link ---------------------------------------------------------------------

@dataclass
class JointHW:
    key: str
    dxl_id: int
    model: MotorModel
    direction: int
    offset: float
    limits: tuple[float, float]
    is_gripper: bool


@dataclass
class HWState:
    present: np.ndarray | None = None          # [q1..q4, gripper_m] measured
    ticks: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)  # id -> error byte
    loop_hz: float = 0.0
    read_failures: int = 0


class HardwareLink:
    def __init__(self, cfg, bus_factory: Callable[[], DxlBus] = SdkBus,
                 status_cb: Callable[[str, str], None] | None = None):
        self.cfg = cfg
        self.hwc = cfg.hardware
        self.bus_factory = bus_factory
        self.bus: DxlBus | None = None
        self.status_cb = status_cb or (lambda msg, level="info": None)
        self.joints = [JointHW(j.key, j.dxl_id, MOTOR_MODELS[j.motor], j.direction, j.offset_rad,
                               tuple(j.limits), j.key == "gripper") for j in cfg.joints]
        self.ids = [j.dxl_id for j in self.joints]
        self.io_lock = threading.Lock()      # serial port: one transaction at a time
        self.state_lock = threading.Lock()   # goal / state shared with the GUI thread
        self.connected = False
        self.torque_on = False
        self.status = "Not connected"
        self.status_level = "info"
        self.state = HWState()
        self.goal: np.ndarray | None = None
        self.last_sent: dict[int, int] = {}
        self.writes_sent = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ---- helpers ------------------------------------------------------------------
    def _say(self, msg: str, level: str = "info"):
        self.status = msg
        self.status_level = level
        self.status_cb(msg, level)

    def _g(self, key):
        return self.hwc[key]

    def to_ticks(self, cmd) -> dict[int, int]:
        out = {}
        for j, v in zip(self.joints, cmd):
            lo, hi = j.limits
            v = max(lo, min(hi, float(v)))
            if j.is_gripper:
                out[j.dxl_id] = gripper_to_tick(v, self._g("gripper_m_closed"), self._g("gripper_m_open"),
                                                self._g("gripper_tick_closed"), self._g("gripper_tick_open"))
            else:
                out[j.dxl_id] = rad_to_tick(v, j.direction, j.offset)
        return out

    def from_ticks(self, ticks: dict[int, int]) -> np.ndarray:
        q = []
        for j in self.joints:
            t = ticks[j.dxl_id]
            if j.is_gripper:
                q.append(tick_to_gripper(t, self._g("gripper_m_closed"), self._g("gripper_m_open"),
                                         self._g("gripper_tick_closed"), self._g("gripper_tick_open")))
            else:
                q.append(tick_to_rad(t, j.direction, j.offset))
        return np.array(q)

    # ---- connection -----------------------------------------------------------------
    def connect(self, port: str | None = None) -> bool:
        port = port or self.hwc.get("port", "COM3")
        with self.io_lock:
            bus = self.bus_factory()
            if not bus.open(port, int(self.hwc.get("baudrate", 1_000_000))):
                self._say(f"Could not open {port} - is the U2D2 plugged in?", "error")
                return False
            missing, wrong = [], []
            for j in self.joints:
                model = bus.ping(j.dxl_id)
                if model is None:
                    missing.append(j.dxl_id)
                elif model != j.model.model_number:
                    wrong.append(f"ID {j.dxl_id}: config says {j.model.name}, motor reports model {model}")
            if missing or wrong:
                bus.close()
                self._say(f"Ping failed for IDs {missing} - check 12 V power and wiring" if missing
                          else "Motor model mismatch: " + "; ".join(wrong), "error")
                return False
            self.bus = bus
            for j in self.joints:
                bus.write(j.dxl_id, ADDR_TORQUE_ENABLE, 1, 0)
                self._configure_locked(j)
            self.connected = True
            self.torque_on = False
            self.last_sent.clear()
        self._intersect_limits()
        self._read_once()
        self._say(f"Connected on {port} - {len(self.ids)} motors answered (torque OFF)", "ok")
        self._start_thread()
        return True

    def _configure_locked(self, j: JointHW):
        """Torque must be off (operating mode is EEPROM)."""
        b = self.bus
        if j.is_gripper:
            b.write(j.dxl_id, ADDR_OPERATING_MODE, 1, MODE_CURRENT_BASED_POSITION)
            b.write(j.dxl_id, j.model.addr_goal_current, 2, self._g("gripper_goal_current"))
            b.write(j.dxl_id, ADDR_PROFILE_ACCELERATION, 4, self._g("gripper_profile_acceleration"))
            b.write(j.dxl_id, ADDR_PROFILE_VELOCITY, 4, self._g("gripper_profile_velocity"))
        else:
            b.write(j.dxl_id, ADDR_OPERATING_MODE, 1, MODE_POSITION)
            b.write(j.dxl_id, ADDR_PROFILE_VELOCITY, 4, self._g("profile_velocity"))
            b.write(j.dxl_id, ADDR_PROFILE_ACCELERATION, 4, self._g("profile_acceleration"))
            b.write(j.dxl_id, ADDR_POSITION_D_GAIN, 2, self._g("position_d_gain"))
            b.write(j.dxl_id, ADDR_POSITION_I_GAIN, 2, self._g("position_i_gain"))
            b.write(j.dxl_id, ADDR_POSITION_P_GAIN, 2, self._g("position_p_gain"))

    def _intersect_limits(self):
        """Never command past the motor's own EEPROM travel limits."""
        for j in self.joints:
            if j.is_gripper:
                continue
            with self.io_lock:
                lo_t = self.bus.read(j.dxl_id, ADDR_MIN_POSITION_LIMIT, 4)
                hi_t = self.bus.read(j.dxl_id, ADDR_MAX_POSITION_LIMIT, 4)
            if lo_t is None or hi_t is None:
                continue
            a, b = sorted((tick_to_rad(lo_t, j.direction, j.offset), tick_to_rad(hi_t, j.direction, j.offset)))
            lo, hi = max(j.limits[0], a), min(j.limits[1], b)
            if hi > lo:
                j.limits = (lo, hi)

    def disconnect(self):
        self._stop_thread()
        with self.io_lock:
            if self.connected and self.bus is not None:
                for i in self.ids:
                    self.bus.write(i, ADDR_TORQUE_ENABLE, 1, 0)
                self.bus.close()
            self.connected = False
            self.torque_on = False
            self.last_sent.clear()
        self._say("Disconnected (torque off)", "info")

    # ---- torque -------------------------------------------------------------------------
    def enable_torque(self) -> np.ndarray | None:
        """Read present positions, make them the goal, THEN energise: torque-on
        never moves the arm. Returns the measured pose (the caller must sync
        its own targets to it) or None if it refused."""
        present = self._read_once()
        if present is None:
            self._say("Could not read present positions - torque NOT enabled", "error")
            return None
        if self.state.errors:
            self._say("Clear hardware errors before enabling torque", "error")
            return None
        with self.state_lock:
            self.goal = present.copy()
        with self.io_lock:
            ticks = self.to_ticks(present)
            self.bus.sync_write(ADDR_GOAL_POSITION, 4, ticks)
            self.last_sent = dict(ticks)
            for i in self.ids:
                self.bus.write(i, ADDR_TORQUE_ENABLE, 1, 1)
            ok = all(self.bus.read(i, ADDR_TORQUE_ENABLE, 1) == 1 for i in self.ids)
            self.torque_on = ok
        if not ok:
            self._say("Torque enable did not take effect - check 12 V supply", "error")
            return None
        self._say("Torque ON - motors follow the controller", "warn")
        return present

    def disable_torque(self, reason: str = "Torque off"):
        if not self.connected:
            return
        with self.io_lock:
            for i in self.ids:
                self.bus.write(i, ADDR_TORQUE_ENABLE, 1, 0)
            self.torque_on = False
            self.last_sent.clear()      # the arm may be moved by hand now
        self._say(reason, "warn")

    def estop(self):
        self.disable_torque("E-STOP: torque removed from all motors")

    # ---- goals / feedback ---------------------------------------------------------------
    def set_goal(self, cmd):
        with self.state_lock:
            self.goal = np.array(cmd, dtype=float)

    def present(self) -> np.ndarray | None:
        with self.state_lock:
            return None if self.state.present is None else self.state.present.copy()

    def _read_once(self) -> np.ndarray | None:
        with self.io_lock:
            if not self.connected and self.bus is None:
                return None
            ticks = self.bus.sync_read(ADDR_PRESENT_POSITION, 4, self.ids)
        if not ticks or len(ticks) != len(self.ids):
            with self.state_lock:
                self.state.read_failures += 1
            return None
        q = self.from_ticks(ticks)
        with self.state_lock:
            self.state.ticks = ticks
            self.state.present = q
        return q

    def _write_goal(self):
        with self.state_lock:
            goal = None if self.goal is None else self.goal.copy()
        if goal is None:
            return
        with self.io_lock:
            if not self.torque_on:
                return
            ticks = self.to_ticks(goal)
            changed = {i: t for i, t in ticks.items() if self.last_sent.get(i) != t
                       and i not in self.state.errors}
            if changed and self.bus.sync_write(ADDR_GOAL_POSITION, 4, changed):
                self.last_sent.update(changed)
                self.writes_sent += 1

    def poll_errors(self) -> dict[int, int]:
        errs = {}
        with self.io_lock:
            for i in self.ids:
                e = self.bus.read(i, ADDR_HARDWARE_ERROR, 1)
                if e:
                    errs[i] = e
        new = {i: e for i, e in errs.items() if i not in self.state.errors}
        with self.state_lock:
            self.state.errors = errs
        for i, e in new.items():
            self._say(f"Motor ID {i}: {decode_hw_error(e)} - goals to it are held; reboot it from the "
                      "Hardware page once the cause is cleared", "error")
        return errs

    def recover(self, dxl_id: int) -> bool:
        """Explicit reboot of one motor + restore its RAM settings. Torque on
        that motor is restored only if the arm is energised, and its goal is
        first set to where it is now so it does not jump."""
        j = next(j for j in self.joints if j.dxl_id == dxl_id)
        with self.io_lock:
            self.bus.reboot(dxl_id)
            time.sleep(0.3 if not getattr(self.bus, "is_mock", False) else 0.0)
            self.bus.write(dxl_id, ADDR_TORQUE_ENABLE, 1, 0)
            self._configure_locked(j)
            self.last_sent.pop(dxl_id, None)
            pos = self.bus.read(dxl_id, ADDR_PRESENT_POSITION, 4)
            if pos is not None:
                self.bus.write(dxl_id, ADDR_GOAL_POSITION, 4, pos)
                self.last_sent[dxl_id] = pos
            if self.torque_on:
                self.bus.write(dxl_id, ADDR_TORQUE_ENABLE, 1, 1)
            err = self.bus.read(dxl_id, ADDR_HARDWARE_ERROR, 1)
        ok = not err
        with self.state_lock:
            if ok:
                self.state.errors.pop(dxl_id, None)
        if ok and pos is not None:
            # Hold the recovered joint where it is: overwrite the shared goal.
            present = self._read_once()
            if present is not None:
                with self.state_lock:
                    if self.goal is not None:
                        k = self.ids.index(dxl_id)
                        self.goal[k] = present[k]
        self._say(f"Motor ID {dxl_id} rebooted and reconfigured" if ok else
                  f"Motor ID {dxl_id} still reports {decode_hw_error(err or 0)}", "ok" if ok else "error")
        return ok

    # ---- I/O thread ---------------------------------------------------------------------
    def step_io(self):
        """One I/O cycle (also called directly by tests)."""
        self._read_once()
        self._write_goal()

    def _loop(self):
        period = 1.0 / float(self.hwc.get("rate_hz", 30))
        last_err = 0.0
        t_prev = None
        deadline = time.perf_counter()
        while not self._stop.is_set():
            t0 = time.perf_counter()
            self.step_io()
            if t0 - last_err > 1.0:
                self.poll_errors()
                last_err = t0
            if t_prev is not None:
                hz = 1.0 / max(t0 - t_prev, 1e-6)
                with self.state_lock:
                    self.state.loop_hz = hz if self.state.loop_hz == 0 else 0.9 * self.state.loop_hz + 0.1 * hz
            t_prev = t0
            # Absolute deadlines: timer jitter (about 15 ms on Windows) averages
            # out instead of accumulating, so the mean rate stays at rate_hz.
            deadline += period
            now = time.perf_counter()
            if deadline < now - period:
                deadline = now                  # fell far behind (bus stall): don't burst
            self._stop.wait(max(0.0, deadline - now))

    def _start_thread(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="dxl-io", daemon=True)
        self._thread.start()

    def _stop_thread(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._thread = None


class DynamixelArmIO:
    """ArmIO adapter: the controller writes commands, reads measured pose."""

    def __init__(self, link: HardwareLink, name: str = "hw", base_pos=(0, 0, 0), base_yaw: float = 0.0):
        self.link = link
        self.name = name
        self.base_pos = np.array(base_pos, dtype=float)
        self.base_yaw = base_yaw
        self._last = np.zeros(5)

    def read(self) -> np.ndarray:
        p = self.link.present()
        if p is not None:
            self._last = p
        return self._last.copy()

    def write(self, cmd) -> None:
        self.link.set_goal(cmd)
