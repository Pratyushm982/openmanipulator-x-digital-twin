"""OPEN-X Control: main application window (pygame) + MuJoCo 3D view."""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import pygame

from our_project.backends.sim import RealtimeClock
from our_project.core import kinematics as K
from our_project.core.grasp import PHYSICS
from our_project.core.session import Session
from our_project.gui import theme as T
from our_project.gui.ui import UI, Column, Rect
from our_project.gui.viewer import Viewer3D

JOG_KEYS = {
    pygame.K_q: "q", pygame.K_w: "w", pygame.K_e: "e", pygame.K_r: "r", pygame.K_a: "a", pygame.K_s: "s",
    pygame.K_d: "d", pygame.K_f: "f", pygame.K_t: "t", pygame.K_g: "g", pygame.K_1: "1", pygame.K_2: "2",
    pygame.K_3: "3", pygame.K_4: "4", pygame.K_5: "5", pygame.K_LEFT: "left", pygame.K_RIGHT: "right",
    pygame.K_UP: "up", pygame.K_DOWN: "down",
}


class App:
    def __init__(self, scene: str = "single"):
        _dpi_aware()
        os.environ.setdefault("SDL_VIDEO_WINDOW_POS", "10,40")
        pygame.init()
        pygame.key.set_repeat(0)
        info = pygame.display.Info()
        ww = int(min(info.current_w * 0.60, info.current_h * 0.88 * T.W / T.H, T.W * 1.25))
        wh = int(ww * T.H / T.W)
        self.window = pygame.display.set_mode((ww, wh), pygame.RESIZABLE)
        pygame.display.set_caption("OPEN-X Control  |  OpenManipulator-X Digital Twin")
        self.ui = UI(self.window)
        self.session = Session(scene)
        self.dual = len(self.session.arms) > 1
        self.viewer = Viewer3D(self.session.world, dual=self.dual)
        self.running = True
        self.page = "manual"
        self.arm_name = "a1"
        self.fps = 60.0
        self.mode = "SIMULATION"
        from our_project.gui.hardware_ctl import HardwareController
        self.hw = HardwareController(self)
        # Page state (kept on the app so it survives page switches).
        p = self.arm.tcp_world()
        self.cart = [float(v) for v in p]
        self.cart_pitch = "auto"
        self.cart_path = "joint"
        self.cart_step = 0.01
        self.cart_msg = ("Enter a target or pick a preset.", "info")
        self.pp_obj = next(iter(self.session.world.objects))
        self.pp_dest = "C" if "C" in self.session.world.spots else next(iter(self.session.world.spots))
        self.pp_custom = [0.12, -0.15]
        self.rec_name = "teach_run"
        self.rec_files = []
        self.rec_msg = ("Ready.", "info")
        self.wp_scroll = 0
        self.wp_msg = ("Capture poses with 'Add current'.", "info")
        self.ws_cache = {}
        self.toast = None
        self.from_pages = {}
        from our_project.gui import panels
        self.panels = panels
        self.refresh_recordings()

    # --- helpers ---------------------------------------------------------------
    @property
    def arm(self):
        return self.session.arms[self.arm_name]

    @property
    def world(self):
        return self.session.world

    def notify(self, msg: str, level: str = "info"):
        self.session.log(msg, level)

    def refresh_recordings(self):
        self.rec_files = self.session.recorder.list_files()

    def start_task(self, name, gen):
        if self.session.runner.start(name, gen):
            self.viewer.clear_trace()
            return True
        return False

    # --- main loop -------------------------------------------------------------------
    def run(self):
        clock = pygame.time.Clock()
        rt = RealtimeClock()
        frame_t = time.perf_counter()
        while self.running:
            events = pygame.event.get()
            for e in events:
                if e.type == pygame.QUIT:
                    self.running = False
            self.ui.begin(events)
            self._shortcuts()
            keys = self._jog_keys()
            blocked = {self.ui.active[1]} if isinstance(self.ui.active, tuple) and self.ui.active[0] == "joint" else set()
            self.session.step(rt.tick(), keys, blocked, self.arm_name)
            self.hw.frame()
            self._update_viewer()
            self.draw()
            self.ui.end()
            pygame.display.flip()
            clock.tick(60)
            now = time.perf_counter()
            self.fps = 0.9 * self.fps + 0.1 / max(now - frame_t, 1e-4)
            frame_t = now
        self.hw.disconnect()
        self.viewer.close()
        pygame.quit()

    def _shortcuts(self):
        if self.ui.typing:
            return
        for e in self.ui.keys_down:
            if e.key == pygame.K_SPACE:
                self.session.estop()
            elif e.key == pygame.K_ESCAPE:
                self.session.stop_all()

    def _jog_keys(self) -> set:
        if self.ui.typing:
            return set()
        pressed = pygame.key.get_pressed()
        return {name for key, name in JOG_KEYS.items() if pressed[key]}

    def _update_viewer(self):
        v = self.viewer
        if not v.running:
            return
        for name, arm in self.session.arms.items():
            v.add_trace_point(name, arm.tcp_world(), arm.busy)
        v.target = None
        if self.page == "cartesian":
            sol = K.ik_auto_pitch(self.arm.to_local(self.cart))
            v.target = (np.array(self.cart), sol.ok)
        v.waypoints = [wp["xyz"] for wp in self.session.waypoints]
        if self.session.ctx.shared.pop("show_grid", False):
            self.ensure_workspace()
            v.show_grid = True
        v.sync()

    def ensure_workspace(self):
        from our_project.core import workspace as WS
        if "cloud" not in self.ws_cache:
            arm = self.session.arms["a1"]
            cloud_local = WS.sample_cloud(6000, arm.arm_limits)
            from our_project.core import tasks as TK
            pick_down, pick_tilt = TK.pick_zone_radii(self.session.ctx, "a1")
            reach_r = WS.max_reach(arm.arm_limits)
            clouds, reach = [], []
            for a in self.session.arms.values():
                clouds.append(np.array([a.to_world(p) for p in cloud_local]))
                reach.append(a.to_world((K.BASE_X, 0.0, 0.0002)))      # centre of the reach / pick discs
            self.ws_cache = {"cloud_local": cloud_local, "cloud": np.vstack(clouds), "reach_r": reach_r,
                             "reach": np.array(reach), "pick_down": pick_down, "pick_tilt": pick_tilt}
            self.viewer.cloud = self.ws_cache["cloud"][::3]
            self.viewer.pick = (pick_down, pick_tilt)
            self.viewer.reach = [(c, reach_r) for c in self.ws_cache["reach"]]
        return self.ws_cache

    # --- drawing ----------------------------------------------------------------------
    def draw(self):
        ui = self.ui
        self.window.fill(T.BG)
        self._header()
        self._rail()
        main = Rect(T.RAIL_W + T.GAP, T.HEADER_H + T.GAP, T.W - T.RAIL_W - T.RIGHT_W - 3 * T.GAP,
                    T.H - T.HEADER_H - T.STATUS_H - 2 * T.GAP)
        right = Rect(T.W - T.RIGHT_W - T.GAP, main.y, T.RIGHT_W, main.h)
        self.panels.draw_page(self, ui, main)
        self._right_column(right)
        self._status_bar()

    def _header(self):
        ui, s = self.ui, self.session
        ui.rect(Rect(0, 0, T.W, T.HEADER_H), T.SURFACE, 0)
        ui.line((0, T.HEADER_H), (T.W, T.HEADER_H), T.EDGE_SOFT)
        ui.rect(Rect(18, 18, 28, 28), T.RED, 7)
        ui.icon("robot", (32, 32), (255, 255, 255), 16)
        x = 58 + ui.text("OPEN-X", (58, 9), T.TEXT, "h1")
        ui.text("CONTROL", (x + 6, 9), T.RED, "h1")
        ui.text("OpenManipulator-X digital twin", (59, 41), T.MUTED, "caption")
        # Status pills.
        px = 292
        estopped = any(a.estopped for a in s.arms.values())
        mode_col = {"SIMULATION": (T.GREEN, T.GREEN_SOFT), "HARDWARE": (T.RED, T.RED_SOFT),
                    "TWIN": (T.AMBER, T.AMBER_SOFT)}[self.mode]
        label = self.mode if self.mode != "TWIN" else "TWIN (MIRROR)"
        if self.mode != "SIMULATION" and self.hw.torque_on:
            label += " - TORQUE ON"
        # (priority, label, colour, soft, dot): when space runs out the
        # lowest-priority pills are dropped so nothing runs under the buttons.
        pills = [(0, label, *mode_col, True)]
        if self.mode != "SIMULATION":
            pills.append((2, f"SPEED {self.hw.speed_scale:.0%}", T.AMBER, T.AMBER_SOFT, True))
        pills.append((5, "DUAL ARM" if self.dual else "SINGLE ARM", T.TEXT_2, T.PANEL_2, False))
        if s.grasp_mode == PHYSICS:
            pills.append((4, "GRASP: PHYSICS", T.BLUE, T.BLUE_SOFT, True))
        else:
            pills.append((3, "GRASP: VIRTUAL", T.AMBER, T.AMBER_SOFT, True))
        if s.recorder.recording:
            pulse = (pygame.time.get_ticks() // 450) % 2 == 0
            pills.append((1, "REC", T.RED if pulse else T.RED_DEEP, T.RED_SOFT, True))
        if estopped:
            pills.append((0, "E-STOP ACTIVE", T.RED, T.RED_SOFT, True))
        limit = T.W - 18 - 132 - 3 * 104 - 104 - 8          # left edge of the RESET button
        width = lambda p: ui.text_width(p[1], "label") + (30 if p[4] else 18) + 8
        while px + sum(width(p) for p in pills) > limit and len(pills) > 1:
            pills.remove(max(pills, key=lambda p: p[0]))
        for _, text, col, soft, dot in pills:
            px += ui.pill(px, 19, text, col, soft, dot) + 8
        # Controls.
        bx = T.W - 18
        w_estop = 132
        r = Rect(bx - w_estop, 13, w_estop, 38)
        if estopped:
            if ui.button(r, "RESUME", "success", "play", tip="Resume from the measured pose"):
                s.resume()
        elif ui.button(r, "E-STOP", "danger", "stop", tip="Emergency stop (Space)"):
            s.estop()
        r2 = Rect(r.x - 104, 13, 96, 38)
        if ui.button(r2, "STOP", "default", "pause", enabled=not estopped, tip="Stop current motion (Esc)"):
            s.stop_all()
            self.notify("Motion stopped by operator.", "warn")
        r3 = Rect(r2.x - 104, 13, 96, 38)
        if ui.button(r3, "HOME", "default", "home", enabled=not estopped, tip="Move all arms home"):
            s.home_all()
        r4 = Rect(r3.x - 104, 13, 96, 38)
        sim = self.mode == "SIMULATION"
        reset_tip = ("Put the objects and the arm(s) back at their start positions" if sim else
                     "Simulation only - disabled while real motors are connected (it would make the arm jump)")
        if ui.button(r4, "RESET", "default", "reset", enabled=sim, tip=reset_tip):
            self.hw.full_reset()
            self.viewer.clear_trace()

    PAGES = [("manual", "Manual", "manual"), ("cartesian", "Cartesian", "cartesian"),
             ("workspace", "Workspace", "workspace"), ("waypoints", "Waypoints", "waypoints"),
             ("teach", "Teach & Replay", "teach"), ("pick", "Pick & Place", "pick"), ("scene", "Scene", "scene"),
             ("demos", "Demos", "demos"), ("hardware", "Hardware", "hardware")]

    def _rail(self):
        ui = self.ui
        ui.rect(Rect(0, T.HEADER_H, T.RAIL_W, T.H - T.HEADER_H - T.STATUS_H), T.SURFACE, 0)
        ui.line((T.RAIL_W, T.HEADER_H), (T.RAIL_W, T.H - T.STATUS_H), T.EDGE_SOFT)
        y = T.HEADER_H + 18
        ui.text("WORKSPACE", (20, y), T.FAINT, "label")
        y += 22
        for key, label, icon in self.PAGES:
            if key == "hardware":
                y += 10
                ui.text("SYSTEM", (20, y), T.FAINT, "label")
                y += 22
            r = Rect(10, y, T.RAIL_W - 20, 38)
            active = self.page == key
            hov = ui.hovered(r)
            if active:
                ui.rect(r, T.PANEL_2, T.RADIUS_SM)
                ui.rect(Rect(r.x, r.y + 8, 3, r.h - 16), T.RED, 2)
            elif hov:
                ui.rect(r, T.PANEL, T.RADIUS_SM)
            col = T.TEXT if active else (T.TEXT_2 if hov else T.MUTED)
            ui.icon(icon, (r.x + 22, r.cy), T.RED if active else col, 15)
            ui.text(label, (r.x + 42, r.cy), col, "body_b" if active else "body", anchor="midleft")
            if hov and ui.clicked and not ui.consumed_click:
                ui.consumed_click = True
                self.page = key
            y += 42
        # Arm selector for dual scenes.
        if self.dual:
            y = T.H - T.STATUS_H - 92
            ui.text("ACTIVE ARM", (20, y), T.FAINT, "label")
            self.arm_name = ui.segmented(Rect(12, y + 20, T.RAIL_W - 24, 34),
                                         [(n, a.label.replace("Arm ", "")) for n, a in self.session.arms.items()],
                                         self.arm_name)
            ui.text("Manual, Cartesian & Teach", (20, y + 64), T.FAINT, "caption")

    def _right_column(self, r: Rect):
        ui, s = self.ui, self.session
        arm = self.arm
        live_h = 356
        c = ui.card(Rect(r.x, r.y, r.w, live_h), f"Live state  -  {arm.label}", arm.status, "robot")
        q = arm.measured()
        col = Column(c, 0)
        for i, spec in enumerate(s.cfg.joints):
            row = col.row(27)
            lo, hi = spec.limits
            within = lo - 1e-3 <= q[i] <= hi + 1e-3
            ui.circle((row.x + 4, row.cy), 3, T.GREEN if within else T.RED)
            ui.text(spec.label, (row.x + 14, row.cy), T.TEXT_2, "body", anchor="midleft")
            if spec.unit == "rad":
                val = f"{math.degrees(q[i]):+7.1f} deg"
                tgt = f"{math.degrees(arm.cmd[i]):+.1f}"
            else:
                gap = arm.io.gripper_gap() * 1000 if hasattr(arm.io, "gripper_gap") else 0
                val = f"{gap:5.1f} mm gap"
                tgt = f"{2 * (0.0235 + arm.cmd[4]) * 1000:.0f} mm"
            bar = Rect(row.x + 92, row.cy - 2, 92, 4)
            ui.rect(bar, T.TRACK, 2)
            f = (q[i] - lo) / (hi - lo)
            ui.circle((bar.x + max(0, min(1, f)) * bar.w, bar.cy), 4, T.RED)
            ui.text(val, (row.r - 62, row.cy), T.TEXT, "body_b", anchor="midright")
            ui.text(tgt, (row.r, row.cy), T.MUTED, "small", anchor="midright")
        col.space(6)
        p, pitch = arm.tcp_local()
        pw = arm.to_world(p)
        row = col.row(18)
        ui.label("Tool centre point (world, m)", (row.x, row.y))
        row = col.row(40)
        for (lab, v), rr in zip(zip("XYZ", pw), row.split_h(3, 8)):
            ui.rect(rr, T.SURFACE, T.RADIUS_SM)
            ui.text(lab, (rr.x + 10, rr.cy), T.RED, "body_b", anchor="midleft")
            ui.text(f"{v:+.4f}", (rr.r - 10, rr.cy), T.TEXT, "metric_sm", anchor="midright")
        row = col.row(22)
        ui.kv(row.x, row.cy, "Gripper pitch", f"{math.degrees(pitch):+.1f} deg below horizontal", row.w)
        row = col.row(22)
        held = s.grasp[self.arm_name].describe()
        ui.kv(row.x, row.cy, "Holding", held, row.w, T.GREEN if held != "nothing" else T.TEXT_2)
        row = col.row(22)
        owner = "E-STOP" if arm.estopped else (arm.owner or "manual").upper()
        ui.kv(row.x, row.cy, "Control owner", owner, row.w, T.RED if arm.estopped else T.TEXT)

        # Task card.
        ty = r.y + live_h + 12
        task_h = 118
        run = s.runner
        sub = "running" if run.running else ("" if run.ok is None else ("done" if run.ok else "failed"))
        c = ui.card(Rect(r.x, ty, r.w, task_h), "Task", sub, "demos")
        if run.running:
            ui.text(run.name, (c.x, c.y), T.TEXT, "body_b", max_w=c.w)
            ui.text(run.step, (c.x, c.y + 20), T.TEXT_2, "small", max_w=c.w)
            frac = arm.progress if arm.busy else 1.0
            ui.progress(Rect(c.x, c.y + 42, c.w, 6), frac)
        elif run.ok is not None:
            ui.text(run.name, (c.x, c.y), T.TEXT_2, "body_b", max_w=c.w)
            ui.icon("check" if run.ok else "error", (c.x + 7, c.y + 30), T.GREEN if run.ok else T.RED, 14)
            ui.text(run.result, (c.x + 20, c.y + 30), T.GREEN if run.ok else T.RED, "small", anchor="midleft",
                    max_w=c.w - 22)
        else:
            ui.text("No task running. Start one from Demos or Pick & Place.", (c.x, c.y), T.MUTED, "small",
                    max_w=c.w)

        # Event log.
        ly = ty + task_h + 12
        c = ui.card(Rect(r.x, ly, r.w, r.b - ly), "Event log", None, "info")
        n = int(c.h // 20)
        for i, e in enumerate(s.last_logs(n)):
            yy = c.y + i * 20
            ui.text(f"{int(e.t // 60):02d}:{e.t % 60:04.1f}", (c.x, yy), T.FAINT, "caption")
            ui.text(e.msg, (c.x + 48, yy), T.LEVEL_COLORS.get(e.level, T.TEXT_2), "small", max_w=c.w - 50)

    def _status_bar(self):
        ui, s = self.ui, self.session
        y = T.H - T.STATUS_H
        ui.rect(Rect(0, y, T.W, T.STATUS_H), T.SURFACE, 0)
        ui.line((0, y), (T.W, y), T.EDGE_SOFT)
        t = s.world.sim_time
        parts = [f"SIM {int(t // 60):02d}:{t % 60:05.2f}", f"RTF {s.world.realtime_factor:.2f}x",
                 f"{self.fps:.0f} FPS", "MuJoCo physics, contacts ON",
                 ("DXL " + ("mock" if self.hw.bus_kind == "mock" else self.hw.port) +
                  (" torque ON" if self.hw.torque_on else " torque off")) if self.hw.connected else "no hardware link",
                 "3D view " + ("open" if self.viewer.running else "closed")]
        ui.text("   |   ".join(parts), (18, y + T.STATUS_H / 2), T.MUTED, "caption", anchor="midleft")
        estopped = any(a.estopped for a in s.arms.values())
        faults = self.hw.connected and bool(self.hw.link.state.errors)
        state, col = ("E-STOP ACTIVE", T.RED) if estopped else ("MOTOR FAULT", T.RED) if faults else (
            ("TASK RUNNING", T.AMBER) if s.runner.running else ("ALL SYSTEMS NORMAL", T.GREEN))
        tw = ui.text(state, (T.W - 18, y + T.STATUS_H / 2), col, "label", anchor="midright")
        ui.circle((T.W - 30 - tw, y + T.STATUS_H / 2), 3.5, col)


def _dpi_aware():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
