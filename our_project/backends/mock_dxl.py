"""In-memory DYNAMIXEL bus for tests and for trying the Hardware page
without an arm. Models what the HardwareLink relies on:

* per-motor XM430 control table (writes to unknown registers are rejected)
* EEPROM registers (operating mode, limits) are write-protected
  while torque is on
* with torque on, Present Position moves toward Goal Position at the
  profile velocity (simple trapezoid-free model, enough for tests)
* faults can be injected: missing IDs, wrong model, overload trip
"""
from __future__ import annotations

import dataclasses
import time

from our_project.backends import dynamixel as DX

EEPROM = {DX.ADDR_OPERATING_MODE, DX.ADDR_MAX_POSITION_LIMIT, DX.ADDR_MIN_POSITION_LIMIT, 36, 38}
COMMON = {DX.ADDR_OPERATING_MODE, DX.ADDR_MAX_POSITION_LIMIT, DX.ADDR_MIN_POSITION_LIMIT,
          DX.ADDR_TORQUE_ENABLE, DX.ADDR_HARDWARE_ERROR, DX.ADDR_POSITION_D_GAIN, DX.ADDR_POSITION_I_GAIN,
          DX.ADDR_POSITION_P_GAIN, DX.ADDR_PROFILE_ACCELERATION, DX.ADDR_PROFILE_VELOCITY,
          DX.ADDR_GOAL_POSITION, DX.ADDR_PRESENT_POSITION, 36, 126}


class MockMotor:
    def __init__(self, dxl_id: int, model: DX.MotorModel, tick: int = 2048):
        self.id = dxl_id
        self.model = model
        self.reg = {a: 0 for a in COMMON}
        self.reg[model.addr_current_limit] = 1193
        self.reg[model.addr_goal_current] = 0
        self.reg[DX.ADDR_MIN_POSITION_LIMIT] = 0
        self.reg[DX.ADDR_MAX_POSITION_LIMIT] = 4095
        self.reg[36] = 885
        self.reg[DX.ADDR_OPERATING_MODE] = DX.MODE_POSITION
        self.reg[DX.ADDR_PRESENT_POSITION] = tick
        self.reg[DX.ADDR_GOAL_POSITION] = tick
        self.pos = float(tick)
        self.reboots = 0

    def valid(self, addr: int) -> bool:
        return addr in self.reg

    def advance(self, dt: float):
        r = self.reg
        if r[DX.ADDR_TORQUE_ENABLE] and not r[DX.ADDR_HARDWARE_ERROR]:
            # profile velocity unit 0.229 rpm -> ticks/s
            vel = max(r[DX.ADDR_PROFILE_VELOCITY], 1) * 0.229 / 60 * 4096
            err = r[DX.ADDR_GOAL_POSITION] - self.pos
            step = max(-vel * dt, min(vel * dt, err))
            self.pos += step
        r[DX.ADDR_PRESENT_POSITION] = int(round(self.pos))


class MockBus:
    is_mock = True

    def __init__(self, cfg, start_pose=None, missing=(), wrong_model=None, realtime: bool = True):
        self.motors: dict[int, MockMotor] = {}
        start_ticks = {}
        if start_pose is not None:
            from our_project.backends.dynamixel import HardwareLink
            start_ticks = HardwareLink(cfg, bus_factory=lambda: self).to_ticks(start_pose)
        for j in cfg.joints:
            if j.dxl_id in missing:
                continue
            model = DX.MOTOR_MODELS[j.motor]
            if wrong_model and j.key == "joint3":      # a motor that reports another model number
                model = dataclasses.replace(model, name="other", model_number=int(wrong_model))
            self.motors[j.dxl_id] = MockMotor(j.dxl_id, model, start_ticks.get(j.dxl_id, 2048))
        self.is_open = False
        self.realtime = realtime
        self._t = time.perf_counter()
        self.log: list[tuple] = []           # (op, id, addr, value)
        self.sync_writes = 0

    # --- simulation ---------------------------------------------------------------
    def tick(self, dt: float | None = None):
        now = time.perf_counter()
        if dt is None:
            dt = now - self._t if self.realtime else 0.0
        self._t = now
        for m in self.motors.values():
            m.advance(dt)

    def trip_overload(self, dxl_id: int):
        m = self.motors[dxl_id]
        m.reg[DX.ADDR_HARDWARE_ERROR] = 1 << 5
        m.reg[DX.ADDR_TORQUE_ENABLE] = 0

    # --- DxlBus -------------------------------------------------------------------
    def open(self, port, baud):
        self.is_open = port != "NOPORT"
        return self.is_open

    def close(self):
        self.is_open = False

    def ping(self, dxl_id):
        m = self.motors.get(dxl_id)
        return m.model.model_number if (m and self.is_open) else None

    def read(self, dxl_id, addr, size):
        m = self.motors.get(dxl_id)
        if not m or not m.valid(addr):
            return None
        self.tick()
        return m.reg[addr]

    def write(self, dxl_id, addr, size, value):
        m = self.motors.get(dxl_id)
        self.log.append(("w", dxl_id, addr, value))
        if not m or not m.valid(addr):
            return False
        if addr in EEPROM and m.reg[DX.ADDR_TORQUE_ENABLE]:
            return False                      # EEPROM is locked while torque is on
        if addr == DX.ADDR_TORQUE_ENABLE and value and m.reg[DX.ADDR_HARDWARE_ERROR]:
            return False                      # a faulted motor refuses torque until rebooted
        m.reg[addr] = int(value)
        return True

    def sync_read(self, addr, size, ids):
        self.tick()
        out = {i: self.motors[i].reg[addr] for i in ids if i in self.motors}
        return out or None

    def sync_write(self, addr, size, values):
        self.sync_writes += 1
        self.log.append(("sync", tuple(sorted(values)), addr, tuple(values[k] for k in sorted(values))))
        for i, v in values.items():
            m = self.motors.get(i)
            if m and m.valid(addr):
                m.reg[addr] = int(v)
        return True

    def reboot(self, dxl_id):
        m = self.motors.get(dxl_id)
        if not m:
            return False
        m.reboots += 1
        keep_pos = m.reg[DX.ADDR_PRESENT_POSITION]
        eeprom = {a: m.reg[a] for a in EEPROM if a in m.reg}
        fresh = MockMotor(dxl_id, m.model, keep_pos)
        fresh.reg.update(eeprom)              # EEPROM survives a reboot, RAM does not
        fresh.reboots = m.reboots
        self.motors[dxl_id] = fresh
        return True
