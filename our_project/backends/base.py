"""Backend interface shared by simulation, mock and real DYNAMIXEL hardware.

An ArmIO is everything the controller needs from 'a robot': measured joint
state in, joint commands out. The controller, tasks and GUI only ever talk to
this interface, which is what lets the same software drive the MuJoCo model,
a mock bus in tests, or the physical arm (with the simulation mirroring it).
"""
from __future__ import annotations

import math
from typing import Protocol

import numpy as np


class ArmIO(Protocol):
    name: str
    base_pos: np.ndarray      # arm base origin in world (m)
    base_yaw: float           # arm base heading in world (rad)

    def read(self) -> np.ndarray:
        """Measured [q1, q2, q3, q4, gripper_m]."""

    def write(self, cmd: np.ndarray) -> None:
        """Commanded [q1, q2, q3, q4, gripper_m]."""


def world_to_local(p, base_pos, base_yaw) -> np.ndarray:
    d = np.asarray(p, dtype=float) - np.asarray(base_pos, dtype=float)
    c, s = math.cos(-base_yaw), math.sin(-base_yaw)
    return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1], d[2]])


def local_to_world(p, base_pos, base_yaw) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    c, s = math.cos(base_yaw), math.sin(base_yaw)
    return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]) + np.asarray(base_pos, dtype=float)
