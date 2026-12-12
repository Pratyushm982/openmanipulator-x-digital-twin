"""Glue between the GUI and the DYNAMIXEL link.

Modes (header pill + Hardware page):
  SIMULATION  MuJoCo only, nothing is sent to motors.
  HARDWARE    the controller drives the real arm: every frame the bound arm's
              command is streamed as the goal (only while torque is on); the
              model shows the same commands, so it is the twin of the command.
  TWIN        mirror: the real arm drives the model (torque normally off, so
              the arm can be hand-guided; the teach recorder still works).

Speed: in HARDWARE and TWIN every motion (tasks, Home, sliders, keys,
playback) is stretched in time by ``speed_scale`` (config
motion.hardware_speed_scale, default 0.5), so the real arm moves slower
than the pure simulation; the motors' profile velocity/acceleration is a
second limit inside the servo firmware.

Safety rules carried over from the reference controller:
  * entering HARDWARE or enabling torque first snaps the model + controller
    to the measured pose, so the real arm never jumps to the simulated one
  * E-STOP (button / Space) removes motor torque as well as stopping the sim
  * faulted motors are never rebooted automatically
"""
from __future__ import annotations

from our_project.backends import dynamixel as DX


class HardwareController:
    def __init__(self, app):
        self.app = app
        self.session = app.session
        self.link: DX.HardwareLink | None = None
        self.bus_kind = "mock"            # "mock" | "u2d2"
        self.port = str(self.session.cfg.hardware.get("port", "COM3"))
        self.arm_name = "a1"
        self.mock_bus = None
        # Motion speed while real motors follow the model (1.0 = simulation speed).
        self.speed_scale = float(self.session.cfg.motion.get("hardware_speed_scale", 0.5))
        self.session.estop_hooks.append(self.estop)

    # --- state ---------------------------------------------------------------------
    @property
    def connected(self) -> bool:
        return self.link is not None and self.link.connected

    @property
    def torque_on(self) -> bool:
        return self.connected and self.link.torque_on

    @property
    def status(self) -> str:
        return self.link.status if self.link else "Not connected"

    def _log(self, msg, level="info"):
        self.session.log(f"[HW] {msg}", level)

    # --- actions -------------------------------------------------------------------
    def connect(self):
        if self.connected:
            return
        cfg = self.session.cfg
        self.arm_name = self.app.arm_name
        if self.bus_kind == "mock":
            from our_project.backends.mock_dxl import MockBus
            # The mock arm starts where the model is, like a real arm left powered off.
            self.mock_bus = MockBus(cfg, start_pose=self.session.arms[self.arm_name].cmd)
            factory = lambda: self.mock_bus
            port = "MOCK"
        else:
            factory = DX.SdkBus
            port = self.port
        self.link = DX.HardwareLink(cfg, bus_factory=factory, status_cb=self._log)
        if not self.link.connect(port):
            self.link = None
            return
        arm = self.session.arms[self.arm_name]
        self._log(f"Bound to {arm.label}. Mode stays {self.app.mode} until you switch.", "info")

    def disconnect(self):
        if self.link:
            self.link.disconnect()
        self.link = None
        if self.app.mode != "SIMULATION":
            self.app.mode = "SIMULATION"
            self.session.set_speed_scale(1.0)
            self._log("Back to SIMULATION mode (full simulation speed).", "info")

    def set_speed_scale(self, scale: float):
        self.speed_scale = float(scale)
        if self.app.mode != "SIMULATION":
            self.session.set_speed_scale(self.speed_scale)
            self._log(f"Hardware motion speed: {self.speed_scale:.0%} of simulation speed.", "info")

    def set_torque(self, on: bool):
        if not self.connected:
            return
        if on:
            if any(a.estopped for a in self.session.arms.values()):
                self._log("Resume from E-STOP before enabling torque.", "warn")
                return
            measured = self.link.enable_torque()
            if measured is not None:
                self.session.runner.stop("Torque enabled - synced to real arm")
                self.session.sync_arm(self.arm_name, measured)
                self._log("Model and controller synced to the measured pose (no jump).", "ok")
        else:
            self.link.disable_torque("Torque off - arm can be moved by hand")

    def set_mode(self, mode: str) -> bool:
        if mode != "SIMULATION" and not self.connected:
            self._log("Connect to a DYNAMIXEL bus first.", "warn")
            return False
        if mode == "HARDWARE":
            q = self.link.present()
            if q is None:
                self._log("No measured pose yet - try again.", "warn")
                return False
            self.session.runner.stop("Switching to HARDWARE")
            self.session.sync_arm(self.arm_name, q)
        if self.app.mode == "TWIN" and mode != "TWIN":
            self.session.arms[self.arm_name].owner = None
        self.app.mode = mode
        # Real motors attached: slow every motion down; pure simulation runs at full speed.
        self.session.set_speed_scale(1.0 if mode == "SIMULATION" else self.speed_scale)
        speed = "full speed" if mode == "SIMULATION" else f"motion at {self.speed_scale:.0%} speed"
        self._log(f"Operating mode: {mode} ({speed})", "info")
        return True

    def full_reset(self):
        """Header RESET button: objects + arms back to the start layout, by
        placing the simulated arms home instantly. Simulation only: with real
        motors attached that would be a jump, so it is refused."""
        if self.app.mode != "SIMULATION":
            self._log("RESET is simulation-only. Switch to SIMULATION mode first (use HOME to move the real arm).",
                      "warn")
            return
        self.session.full_reset()

    def recover(self, dxl_id: int):
        if self.connected:
            self.link.recover(dxl_id)

    def estop(self):
        if self.connected:
            self.link.estop()

    # --- per frame -----------------------------------------------------------------
    def frame(self):
        if not self.connected:
            return
        arm = self.session.arms[self.arm_name]
        if self.app.mode == "HARDWARE":
            if self.link.torque_on:
                self.link.set_goal(arm.cmd)
        elif self.app.mode == "TWIN":
            q = self.link.present()
            if q is not None:
                if arm.busy:
                    arm.stop_motion(silent=True)
                arm.targets = q.copy()
                arm.cmd = q.copy()
                arm.io.write(arm.cmd)
                arm.owner = "mirror"
