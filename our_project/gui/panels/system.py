"""Scene, demos and hardware pages."""
from __future__ import annotations

import math

import numpy as np

from our_project.backends.sim import radial_yaw
from our_project.core import demos as D
from our_project.core import kinematics as K
from our_project.core import tasks as TK
from our_project.gui import theme as T
from our_project.gui.ui import Column, Rect


# --- Scene ----------------------------------------------------------------------------

def scene(app, ui, r: Rect):
    s, w = app.session, app.world
    top_h = 86 + 46 * len(w.objects)
    c = ui.card(Rect(r.x, r.y, r.w, top_h), "Objects", None, "scene")
    head = Rect(c.x, c.y, c.w, 18)
    for txt, x in (("OBJECT", 0), ("POSITION (m)", 128), ("HELD BY", 268), ("PLACE ON SPOT", c.w - 230)):
        ui.text(txt, (head.x + x, head.cy), T.FAINT, "label", anchor="midleft")
    busy = s.runner.running
    for k, (name, obj) in enumerate(w.objects.items()):
        rr = Rect(c.x, c.y + 26 + k * 46, c.w, 40)
        ui.rect(rr, T.SURFACE, T.RADIUS_SM)
        ui.circle((rr.x + 16, rr.cy), 6, obj.color)
        ui.text(obj.label, (rr.x + 30, rr.cy), T.TEXT, "body_b", anchor="midleft")
        p = w.object_pos(name)
        ui.text(f"{p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}", (rr.x + 128, rr.cy), T.TEXT_2, "mono", anchor="midleft")
        holders = [a.label for n, a in s.arms.items() if s.grasp[n].held == name]
        ui.text(", ".join(holders) or "-", (rr.x + 268, rr.cy), T.GREEN if holders else T.FAINT, "small",
                anchor="midleft")
        spots = sorted(w.spots)
        cells = Rect(rr.r - 230, rr.y + 6, 224, 28).split_h(len(spots), 4)
        for sp, cell in zip(spots, cells):
            if ui.button(cell, sp, style="small", enabled=not busy and not any(holders)):
                w.place_on_spot(name, sp)
                s.log(f"{obj.label} placed on spot {sp} (scene setup).", "info")

    y = r.y + top_h + 12
    left, right = Rect(r.x, y, r.w, r.b - y).split_h(2, 12)
    c = ui.card(left, "Scene", None, "reset")
    col = Column(c, 10)
    if ui.button(col.row(40), "Reset objects", "primary", "reset", enabled=not busy):
        s.reset_scene()
        app.viewer.clear_trace()
    if ui.button(col.row(40), "Randomise positions (reachable zone)", icon="reset", enabled=not busy):
        _randomise(app)
    row = col.row(18)
    ui.label("Simulation speed", (row.x, row.y))
    ts = ui.segmented(col.row(32), [(0.0, "Pause"), (0.25, "0.25x"), (0.5, "0.5x"), (1.0, "1x")], w.time_scale)
    if ts != w.time_scale:
        w.time_scale = ts
        s.log(f"Simulation speed {ts:g}x" if ts else "Simulation paused.", "info")

    c = ui.card(right, "3D view", "open" if app.viewer.running else "closed", "camera")
    col = Column(c, 10)
    names = list(app.viewer.presets)
    for pair in (names[:2], names[2:4]):
        cells = col.row(36).split_h(len(pair), 8)
        for n, cell in zip(pair, cells):
            if ui.button(cell, n, active=app.viewer.camera == n, enabled=app.viewer.running):
                app.viewer.set_camera(n)
    a, b = col.row(36).split_h(2, 8)
    if ui.button(a, "Trace: " + ("ON" if app.viewer.show_trace else "OFF"), active=app.viewer.show_trace):
        app.viewer.show_trace = not app.viewer.show_trace
    if ui.button(b, "Clear trace", icon="delete"):
        app.viewer.clear_trace()
    if not app.viewer.running and ui.button(col.row(36), "Reopen 3D view", "primary", "camera"):
        app.viewer.open()
    ui.text("3D view: left-drag rotate, right-drag pan, wheel zoom", (c.x, c.b - 14), T.FAINT,
            "caption", max_w=c.w)


def _randomise(app):
    s, w = app.session, app.world
    rng = np.random.default_rng()
    placed = []
    for name, obj in w.objects.items():
        arm = min(s.arms.values(), key=lambda a: np.linalg.norm(a.io.base_pos[:2] - obj.home_pos[:2]))
        for _ in range(300):
            local = np.array([rng.uniform(0.10, 0.22), rng.uniform(-0.18, 0.18), 0.0])
            p = arm.to_world(local)
            if any(np.linalg.norm(p[:2] - q[:2]) < 0.07 for q in placed) or np.hypot(*(local[:2] - [0.012, 0])) < 0.11:
                continue
            z = s.cfg.grasp["fingertip_clearance_z"]
            if K.ik((local[0], local[1], z), K.PITCH_DOWN, arm.arm_limits).ok and \
               K.ik((local[0], local[1], z + s.cfg.grasp["approach_height"]), K.PITCH_DOWN, arm.arm_limits).ok:
                p[2] = w.object_resting_z(name) + 0.0005
                w.set_object_pose(name, p, radial_yaw(p, arm.io.base_pos, arm.io.base_yaw))
                placed.append(p)
                break
    s.log("Objects placed at random reachable positions.", "info")


# --- Demos ----------------------------------------------------------------------------------

def _single_demos(app):
    s, c = app.session, app.session.ctx
    objs = list(s.world.objects)
    return [
        ("Cartesian tour", "Cartesian XYZ", "Straight-line tool moves to points around the box, including a "
         "45 deg approach.", lambda: D.demo_cartesian_tour(c, app.arm_name)),
        ("Workspace check", "Workspace", "Verifies each spot is reachable, hovers over it, and rejects an "
         "out-of-reach target.", lambda: D.demo_workspace_check(c, app.arm_name)),
        ("Pick & place: box", "Auto task", "Top-down grasp of the box by contact friction, carry, place on "
         "spot C.", lambda: TK.pick_and_place(c, app.arm_name, objs[0], TK.spot_center(c, "C", objs[0]))),
        ("Pick & place: ball", "Auto task", "Same pipeline on a sphere - only two contact points to hold it.",
         lambda: TK.pick_and_place(c, app.arm_name, objs[1], TK.spot_center(c, "D", objs[1]))),
        ("Waypoint program", "Waypoints", "Generates an 8-waypoint program (approach to retract) and executes "
         "it.", lambda: D.demo_waypoints(c, s, app.arm_name, objs[1], "C")),
        ("Teach & replay", "Record / playback", "Records a box transfer, resets the box, replays the recording "
         "and checks repeatability.", lambda: D.demo_teach_replay(c, s, app.arm_name, objs[0], "D")),
        ("Repeatability", "Auto task", "Four transfers: both objects out to C/D and back to A/B.",
         lambda: D.demo_tidy(c, app.arm_name)),
    ]


def _dual_demos(app):
    c = app.session.ctx
    return [   # same order as the full showcase
        ("Mid-air handover", "Dual arm", "Arm A lifts the tall block and presents it; Arm B slides in "
         "sideways under A's fingers, A lets go, B stands it on shelf S.", lambda: D.demo_handover(c)),
        ("Relay hand-off", "Dual arm", "Arm A carries the box to the shared pad H; Arm B collects it and "
         "delivers it to spot E.", lambda: D.demo_relay(c, "obj_box", "a1", "a2", "H", "E")),
        ("Relay back", "Dual arm", "Reverse relay: Arm B returns the box via the pad, Arm A puts it back on A.",
         lambda: D.demo_relay(c, "obj_box", "a2", "a1", "H", "A")),
        ("Parallel jobs", "Dual arm", "Both arms run their own pick & place at once; B waits for the shared "
         "middle zone to clear (interlock).", lambda: D.demo_dual_parallel(c)),
    ]


def demos(app, ui, r: Rect):
    s = app.session
    busy = s.runner.running
    hero = Rect(r.x, r.y, r.w, 96)
    ui.rect(hero, T.PANEL, T.RADIUS, T.EDGE_SOFT)
    ui.rect(Rect(hero.x, hero.y, 4, hero.h), T.RED, 2)
    title = "Dual-arm cooperation" if app.dual else "Simulation showcase"
    ui.text(title, (hero.x + 22, hero.y + 18), T.TEXT, "h2")
    sub = ("Two identical OpenManipulator-X arms sharing one workspace." if app.dual else
           "Real controller, IK and physics - objects move only by contact.")
    ui.text(sub, (hero.x + 22, hero.y + 46), T.TEXT_2, "small")
    ui.text("Grasp: " + s.grasp_mode.upper(), (hero.x + 22, hero.y + 68), T.BLUE if s.grasp_mode == "physics"
            else T.AMBER, "label")
    b1 = Rect(hero.r - 196, hero.y + 18, 176, 40)
    if ui.button(b1, "RUN FULL SHOWCASE", "solid", "play",
                 enabled=not busy and not any(a.estopped for a in s.arms.values())):
        s.reset_scene()
        if app.dual:
            app.start_task("Dual showcase", D.demo_dual_showcase(s.ctx))
        else:
            app.start_task("Full showcase", D.demo_full_showcase(s.ctx, s, app.arm_name))
    if busy:
        if ui.button(Rect(hero.r - 196, hero.y + 62, 176, 26), "Stop task", "default", "stop", style="small"):
            s.runner.stop()
    elif ui.button(Rect(hero.r - 196, hero.y + 62, 176, 26), "Reset objects", "ghost", "reset", style="small"):
        s.reset_scene()

    items = _dual_demos(app) if app.dual else _single_demos(app)
    # During a full showcase, light up the card of the demo it is running.
    showcase = s.runner.name in D.SHOWCASE_TASKS
    sc = s.ctx.shared.get("showcase", {}) if showcase else {}
    sc_current = sc.get("current") if busy else None
    sc_done = sc.get("done", [])
    grid = Rect(r.x, r.y + 108, r.w, r.h - 108)
    cols = 2
    rows = math.ceil(len(items) / cols)
    ch = min(150, (grid.h - (rows - 1) * 12) / rows)
    cw = (grid.w - 12) / 2
    for k, (name, tag, desc, make) in enumerate(items):
        cr = Rect(grid.x + (k % cols) * (cw + 12), grid.y + (k // cols) * (ch + 12), cw, ch)
        running = busy and (s.runner.name == name or sc_current == name)
        done_in_showcase = name in sc_done and not running
        fill = T.GREEN_SOFT if running else T.PANEL
        ui.rect(cr, fill, T.RADIUS, T.GREEN if running else T.EDGE_SOFT)
        if running:
            ui.rect(Rect(cr.x, cr.y + 10, 4, cr.h - 20), T.GREEN, 2)
        ui.text(f"{k + 1:02d}", (cr.x + 16, cr.y + 14), T.GREEN if running else T.RED, "h3")
        ui.text(name, (cr.x + 46, cr.y + 14), T.TEXT, "h3")
        tag_txt = "NOW RUNNING" if running else tag.upper()
        tw = ui.text_width(tag_txt, "label") + 16
        ui.rect(Rect(cr.r - tw - 14, cr.y + 13, tw, 20), T.GREEN if running else T.SURFACE, 10,
                None if running else T.EDGE_SOFT)
        ui.text(tag_txt, (cr.r - tw / 2 - 14, cr.y + 23), T.BG if running else T.TEXT_2, "label", anchor="center")
        _wrap(ui, desc, cr.x + 16, cr.y + 44, cr.w - 32, T.TEXT_2, "small", 2 if running else 3)
        br = Rect(cr.x + 16, cr.b - 42, 110, 30)
        if running:
            ui.progress(Rect(cr.x + 16, cr.b - 26, cr.w - 32, 6), app.arm.progress)
            ui.text(s.runner.step, (cr.x + 16, cr.b - 46), T.TEXT, "small", max_w=cr.w - 32)
        elif ui.button(br, "RUN", "primary", "play", enabled=not busy and not app.arm.estopped):
            app.start_task(name, make())
        if done_in_showcase:
            ui.icon("check", (br.r + 20, br.cy), T.GREEN, 14)
            ui.text("Done in showcase", (br.r + 32, br.cy), T.GREEN, "caption", anchor="midleft")
        elif not running and s.runner.name == name and s.runner.ok is not None:
            ui.text(("Passed: " if s.runner.ok else "Failed: ") + s.runner.result, (br.r + 12, br.cy),
                    T.GREEN if s.runner.ok else T.RED, "caption", anchor="midleft", max_w=cr.w - 150)


def _wrap(ui, text, x, y, w, color, style, max_lines):
    words, line, lines = text.split(), "", []
    for wd in words:
        trial = (line + " " + wd).strip()
        if ui.text_width(trial, style) > w and line:
            lines.append(line)
            line = wd
        else:
            line = trial
    if line:
        lines.append(line)
    for i, ln in enumerate(lines[:max_lines]):
        ui.text(ln, (x, y + i * 18), color, style)


# --- Hardware ----------------------------------------------------------------------------------

def hardware(app, ui, r: Rect):
    from our_project.gui.panels import hardware_page
    hardware_page.draw(app, ui, r)
