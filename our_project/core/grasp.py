"""Grasp monitoring.

PHYSICS mode (default): an object counts as held only when BOTH finger pads
are in contact with it while the gripper is commanded closed - the hold
itself comes purely from simulated contact friction.

VIRTUAL mode (fallback, always labelled in the UI): when an object is
verified to sit between the closing pads, a weld constraint locks it to the
gripper; opening the gripper removes the weld and normal physics resumes.
"""
from __future__ import annotations

import numpy as np

PHYSICS = "physics"
VIRTUAL = "virtual"


class GraspMonitor:
    def __init__(self, arm, io, world):
        self.arm = arm            # ArmController
        self.io = io              # SimArmIO
        self.world = world
        self.mode = PHYSICS
        self.held: str | None = None
        self.welded: str | None = None
        self._weld_cmd = 0.0
        self.contacts = {"l": set(), "r": set()}

    def set_mode(self, mode: str):
        if mode == self.mode:
            return
        if self.welded:
            self.io.set_weld(self.welded, False)
            self.welded = None
        self.mode = mode

    def _closing(self) -> bool:
        return self.arm.cmd[4] < self.arm.cfg.gripper_open - 0.004

    # Pad geometry in the link5 frame (see openx_arm.xml): pad centre 126.7 mm
    # along the tool axis, 32 mm long (x) and 22 mm high (z).
    PAD_X, PAD_HALF_LEN, PAD_HALF_H = 0.1267, 0.016, 0.011

    def _between_pads(self, name: str) -> bool:
        """Object centred between the pads, overlapping them by a useful amount,
        and the pads closed onto its width. Works for any grip orientation and
        for off-centre grips on a tall object (extents are taken along the
        gripper's own axes)."""
        obj = self.world.objects[name]
        rel = self.io.object_in_gripper_frame(obj)
        ext = self.io.object_extent_in_gripper_frame(obj)
        x_ok = abs(rel[0] - self.PAD_X) <= ext[0] + self.PAD_HALF_LEN - 0.008
        y_ok = abs(rel[1]) <= 0.008
        z_ok = abs(rel[2]) <= ext[2] + self.PAD_HALF_H - 0.006
        gap_ok = self.io.gripper_gap() <= 2 * ext[1] + 0.004
        return x_ok and y_ok and z_ok and gap_ok

    def update(self):
        self.contacts = self.io.pad_contacts()
        bilateral = self.contacts["l"] & self.contacts["r"]
        if self.mode == VIRTUAL:
            if self.welded:
                if self.arm.cmd[4] > self._weld_cmd + 0.003:
                    self.io.set_weld(self.welded, False)
                    self.welded = None
            elif self._closing():
                for name in self.world.objects:
                    if self._between_pads(name):
                        self.io.set_weld(name, True)
                        self.welded = name
                        self._weld_cmd = float(self.arm.cmd[4])
                        break
            self.held = self.welded
        else:
            self.held = next(iter(sorted(bilateral)), None) if self._closing() else None

    def describe(self) -> str:
        if self.held:
            label = self.world.objects[self.held].label
            return f"{label} ({'virtual weld' if self.mode == VIRTUAL else 'contact grip'})"
        return "nothing"
