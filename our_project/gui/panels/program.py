"""Waypoints, teach & replay, and pick & place pages."""
from __future__ import annotations

import math

import numpy as np
import pygame

from our_project.core import demos as D
from our_project.core import kinematics as K
from our_project.core import tasks as TK
from our_project.core.grasp import PHYSICS, VIRTUAL
from our_project.gui import theme as T
from our_project.gui.ui import Column, Rect


# --- Waypoints ------------------------------------------------------------------------

def waypoints(app, ui, r: Rect):
    s = app.session
    wps = s.waypoints
    list_h = r.h - 212
    c = ui.card(Rect(r.x, r.y, r.w, list_h), "Waypoint program", f"{len(wps)} waypoint(s)", "waypoints")
    head = Rect(c.x, c.y, c.w, 20)
    for txt, x in (("#", 0), ("X", 40), ("Y", 120), ("Z", 200), ("PITCH", 280), ("GRIPPER", 360), ("ARM", c.w - 40)):
        ui.text(txt, (head.x + x, head.cy), T.FAINT, "label", anchor="midleft")
    rows_area = Rect(c.x, c.y + 26, c.w, c.h - 26)
    n_vis = int(rows_area.h // 30)
    if ui.hovered(rows_area) and ui.wheel:
        app.wp_scroll = max(0, min(max(0, len(wps) - n_vis), app.wp_scroll - ui.wheel))
    app.wp_scroll = min(app.wp_scroll, max(0, len(wps) - n_vis))
    active_idx = None
    if s.runner.running and "Waypoint" in s.runner.step:
        try:
            active_idx = int(s.runner.step.split()[1].split("/")[0]) - 1
        except (IndexError, ValueError):
            active_idx = None
    for k in range(n_vis):
        i = app.wp_scroll + k
        if i >= len(wps):
            break
        wp = wps[i]
        rr = Rect(rows_area.x, rows_area.y + k * 30, rows_area.w, 26)
        ui.rect(rr, T.RED_SOFT if i == active_idx else (T.PANEL_2 if k % 2 == 0 else T.PANEL), T.RADIUS_SM)
        x, y, z = wp["xyz"]
        closed = wp["grip"] < s.cfg.gripper_open - 0.004
        vals = [(f"{i + 1:02d}", 8, T.RED), (f"{x:+.3f}", 40, T.TEXT), (f"{y:+.3f}", 120, T.TEXT),
                (f"{z:+.3f}", 200, T.TEXT), (f"{math.degrees(wp['pitch']):.0f} deg", 280, T.TEXT_2),
                ("CLOSED" if closed else "OPEN", 360, T.AMBER if closed else T.GREEN),
                (s.arms[wp["arm"]].label[-1], rr.w - 40, T.TEXT_2)]
        for txt, dx, col in vals:
            ui.text(txt, (rr.x + dx, rr.cy), col, "body_b" if dx == 8 else "mono", anchor="midleft")
    if not wps:
        ui.text("No waypoints yet: move the arm and press 'Add current pose', or generate one below.",
                (rows_area.x, rows_area.y + 8), T.MUTED, "small", max_w=rows_area.w)

    y = r.y + list_h + 12
    c = ui.card(Rect(r.x, y, r.w, r.b - y), "Edit & run", None, "play")
    col = Column(c, 8)
    busy = app.session.runner.running or app.arm.busy
    b = col.row(34).split_h(4, 8)
    if ui.button(b[0], "Add current pose", "success", "add", enabled=not app.arm.estopped):
        app.wp_msg = (s.add_waypoint(app.arm_name), "ok")
    if ui.button(b[1], "Remove last", icon="remove", enabled=bool(wps) and not busy):
        wps.pop()
        app.wp_msg = ("Last waypoint removed.", "info")
    if ui.button(b[2], "Clear all", icon="delete", enabled=bool(wps) and not busy):
        wps.clear()
        app.wp_msg = ("Waypoint list cleared.", "info")
    if ui.button(b[3], "EXECUTE", "solid", "play", enabled=bool(wps) and not busy):
        arm_name = wps[0]["arm"]
        app.start_task("Waypoint program", D.run_waypoints(s.ctx, arm_name, list(wps)))
    b = col.row(34).split_h(2, 8)
    objs = list(s.world.objects)
    if ui.button(b[0], f"Generate: {s.world.objects[objs[0]].label} -> spot C", icon="waypoints", enabled=not busy):
        wps[:] = D.pick_place_waypoints(s.ctx, app.arm_name, objs[0], TK.spot_center(s.ctx, "C", objs[0]))
        app.wp_msg = ("8-waypoint pick & place program generated. Press EXECUTE.", "ok")
    if len(objs) > 1 and ui.button(b[1], f"Generate: {s.world.objects[objs[1]].label} -> spot D", icon="waypoints",
                                   enabled=not busy):
        wps[:] = D.pick_place_waypoints(s.ctx, app.arm_name, objs[1], TK.spot_center(s.ctx, "D", objs[1]))
        app.wp_msg = ("8-waypoint pick & place program generated. Press EXECUTE.", "ok")
    row = col.row(20)
    msg, lvl = app.wp_msg
    ui.text(msg, (row.x, row.cy), T.LEVEL_COLORS[lvl], "small", anchor="midleft", max_w=row.w)


# --- Teach & replay ---------------------------------------------------------------------

def teach(app, ui, r: Rect):
    s, arm = app.session, app.arm
    rec = s.recorder
    left, right = Rect(r.x, r.y, r.w, 250).split_h(2, 12)
    c = ui.card(left, "Recorder", "REC" if rec.recording else None, "record", T.RED)
    col = Column(c, 10)
    if rec.recording:
        if ui.button(col.row(46), "STOP RECORDING", "danger", "stop"):
            rec.stop()
            app.rec_msg = (f"Recorded {len(rec.samples)} samples ({rec.duration:.1f} s).", "ok")
            s.log(app.rec_msg[0], "ok")
    else:
        if ui.button(col.row(46), "START RECORDING", "primary", "record", enabled=not arm.estopped):
            s.record_arm = app.arm_name
            rec.start(s.world.sim_time, "command")
            app.rec_msg = ("Recording... move the arm (sliders, keys, Cartesian, tasks).", "warn")
            s.log("Recording started.", "info")
    row = col.row(26)
    ui.kv(row.x, row.cy, "Samples", f"{len(rec.samples)}", row.w)
    row = col.row(26)
    ui.kv(row.x, row.cy, "Duration", f"{rec.duration:.2f} s", row.w)
    row = col.row(26)
    ui.kv(row.x, row.cy, "Source", "commanded pose stream (sim)" if rec.source == "command" else "measured encoders",
          row.w, T.TEXT_2, "small")
    msg, lvl = app.rec_msg
    ui.text(msg, (c.x, c.b - 10), T.LEVEL_COLORS[lvl], "small", max_w=c.w)

    c = ui.card(right, "Playback", None, "play")
    col = Column(c, 10)
    playing = arm.owner == "playback" and arm.busy
    b = col.row(42).split_h(3, 8)
    if ui.button(b[0], "PLAY", "solid", "play", enabled=len(rec.samples) > 1 and not playing and not arm.estopped
                 and not rec.recording and not s.runner.running):
        try:
            arm.run(rec.playback_segments(arm), owner="playback")
            app.viewer.clear_trace()
            app.rec_msg = ("Playback running (eases into the first frame).", "ok")
        except ValueError as exc:
            app.rec_msg = (str(exc), "error")
    if ui.button(b[1], "RESUME" if arm.paused else "PAUSE", "warn" if arm.paused else "default",
                 "play" if arm.paused else "pause", enabled=playing):
        arm.paused = not arm.paused
    if ui.button(b[2], "STOP", icon="stop", enabled=playing):
        arm.stop_motion()
        app.rec_msg = ("Playback stopped.", "warn")
    row = col.row(18)
    ui.label("Speed", (row.x, row.y))
    arm.speed = ui.segmented(col.row(32), [(0.5, "0.5x"), (1.0, "1x"), (2.0, "2x")], arm.speed)
    row = col.row(8)
    ui.progress(row, arm.progress if playing else 0.0)
    seg = arm.segment
    ui.text(f"{seg.label}: {arm.seg_t:.1f} / {seg.duration:.1f} s" if playing and seg else "Idle",
            (c.x, c.b - 10), T.TEXT_2, "small")

    y = r.y + 262
    c = ui.card(Rect(r.x, y, r.w, r.b - y), "Recordings", None, "save")
    row = Rect(c.x, c.y, c.w, 34)
    a, b, d = row.cols([5, 2, 2], 8)
    app.rec_name, _ = ui.text_field("rec_name", a, app.rec_name, "file name")
    if ui.button(b, "Save", icon="save", enabled=len(rec.samples) > 1 and not rec.recording):
        try:
            path = rec.save(app.rec_name)
            app.rec_msg = (f"Saved {path.name}", "ok")
            s.log(f"Recording saved: {path.name}", "ok")
            app.refresh_recordings()
        except (ValueError, OSError) as exc:
            app.rec_msg = (str(exc), "error")
    if ui.button(d, "Refresh", icon="reset"):
        app.refresh_recordings()
    list_area = Rect(c.x, c.y + 46, c.w, c.h - 46)
    if not app.rec_files:
        ui.text("No saved recordings yet.", (list_area.x, list_area.y), T.MUTED, "small")
    for k, path in enumerate(app.rec_files[: int(list_area.h // 34)]):
        rr = Rect(list_area.x, list_area.y + k * 34, list_area.w, 30)
        ui.rect(rr, T.PANEL_2 if k % 2 == 0 else T.PANEL, T.RADIUS_SM)
        ui.icon("open", (rr.x + 14, rr.cy), T.TEXT_2, 13)
        ui.text(path.stem, (rr.x + 30, rr.cy), T.TEXT, "body", anchor="midleft", max_w=rr.w - 140)
        if ui.button(Rect(rr.r - 84, rr.y + 3, 80, 24), "Load", style="small", enabled=not rec.recording):
            try:
                rec.load(path)
                app.rec_msg = (f"Loaded {path.name}: {len(rec.samples)} samples, {rec.duration:.1f} s.", "ok")
            except (ValueError, KeyError, OSError) as exc:
                app.rec_msg = (f"Load failed: {exc}", "error")


# --- Pick & place ----------------------------------------------------------------------

STAGES = [("Approach", "Approach"), ("Descend", "Descend"), ("Close", "Close"), ("Lift", "Lift"),
          ("Carry", "Carry"), ("Lower", "Lower"), ("Release", "Release"), ("Retract", "Retract")]


def _pp_check(app, obj: str, dest):
    """Can the arm pick ``obj`` and put it at ``dest`` (straight down or with
    the gripper tilted)? Cached; not re-planned while a task is moving things."""
    s = app.session
    key = (app.arm_name, obj, tuple(np.round(s.world.object_pos(obj), 3)), tuple(np.round(dest, 3)))
    cache = getattr(app, "_pp_cache", None)
    if cache and (cache[0] == key or s.runner.running):
        return cache[1]
    try:
        pk = TK.plan_pick(s.ctx, app.arm_name, obj)
        obj_res = (True, "Reachable - " + ("straight down" if not pk.tilted else pk.describe()))
    except TK.TaskError:
        obj_res = (False, "Out of reach - move it (Scene page)")
    try:
        TK.plan_pick_and_place(s.ctx, app.arm_name, obj, dest)
        dest_res = (True, "Destination reachable")
    except TK.TaskError as exc:
        dest_res = (False, str(exc) if obj_res[0] else "-")
    app._pp_cache = (key, (obj_res, dest_res))
    return obj_res, dest_res


def pick_place(app, ui, r: Rect):
    s = app.session
    left, right = Rect(r.x, r.y, r.w, r.h).cols([3, 2], 12)
    col = Column(left, 12)
    c = ui.card(col.row(150), "1  Object", None, "pick")
    objs = list(s.world.objects.items())
    app.pp_obj = ui.segmented(Rect(c.x, c.y, c.w, 34), [(n, o.label) for n, o in objs], app.pp_obj)
    p = s.world.object_pos(app.pp_obj)
    ui.text(f"Live position  X {p[0]:+.3f}  Y {p[1]:+.3f}  Z {p[2]:+.3f}", (c.x, c.y + 50), T.TEXT_2, "mono")
    obj_slot = (c.x, c.y + 82)

    c = ui.card(col.row(168), "2  Destination", None, "target")
    spots = sorted(s.world.spots)
    opts = [(sp, f"Spot {sp}" if len(spots) <= 5 else sp) for sp in spots] +         [("custom", "Custom" if len(spots) <= 5 else "XY")]
    app.pp_dest = ui.segmented(Rect(c.x, c.y, c.w, 34), opts, app.pp_dest, "small")
    if app.pp_dest == "custom":
        a, b, d = Rect(c.x, c.y + 46, c.w, 32).cols([3, 3, 3], 8)
        app.pp_custom[0], _ = ui.number_field("ppx", a, app.pp_custom[0], "{:+.3f}", suffix=" X")
        app.pp_custom[1], _ = ui.number_field("ppy", b, app.pp_custom[1], "{:+.3f}", suffix=" Y")
        if ui.button(d, "Tool XY", style="small"):
            t = app.arm.tcp_world()
            app.pp_custom = [float(t[0]), float(t[1])]
        dest = np.array([app.pp_custom[0], app.pp_custom[1], s.world.object_resting_z(app.pp_obj)])
    else:
        dest = TK.spot_center(s.ctx, app.pp_dest, app.pp_obj)
        ui.text(f"Object centre will be placed at  X {dest[0]:+.3f}  Y {dest[1]:+.3f}", (c.x, c.y + 54),
                T.TEXT_2, "mono")
    (ok, obj_msg), (okd, dest_msg) = _pp_check(app, app.pp_obj, dest)
    for (x, y), good, msg in ((obj_slot, ok, obj_msg), ((c.x, c.y + 96), okd, dest_msg)):
        ui.icon("check" if good else "warn", (x + 7, y), T.GREEN if good else T.AMBER, 13)
        ui.text(msg, (x + 22, y), T.GREEN if good else T.AMBER, "small", anchor="midleft", max_w=c.w - 24)

    c = ui.card(col.row(142), "3  Grasp method", None, "grip")
    mode = ui.segmented(Rect(c.x, c.y, c.w, 34), [(PHYSICS, "Physics (contact)"),
                                                   (VIRTUAL, "Virtual (labelled)")], s.grasp_mode)
    if mode != s.grasp_mode:
        s.set_grasp_mode(mode)
    text = ("Held by finger contact and friction only." if mode == PHYSICS else
            "Object is locked to the gripper once it is between the pads.")
    ui.text(text, (c.x, c.y + 48), T.TEXT_2 if mode == PHYSICS else T.AMBER, "small", max_w=c.w)

    row = col.row(52)
    busy = s.runner.running
    if ui.button(row, "PLAN & EXECUTE", "solid", "play", enabled=not busy and not app.arm.estopped):
        name = f"Pick & place: {s.world.objects[app.pp_obj].label}"
        # In the dual cell finish parked (gripper tucked beside the base, clear of the middle).
        app.start_task(name, TK.pick_and_place(s.ctx, app.arm_name, app.pp_obj, dest,
                                               rest_pose="park" if app.dual else "ready"))
    if busy and ui.button(col.row(34), "Stop task", icon="stop"):
        s.runner.stop()

    c = ui.card(right, "Sequence", "live", "demos")
    run = s.runner
    step = run.step if run.running else ""
    current = None
    for k, (key, _) in enumerate(STAGES):
        if key.lower() in step.lower():
            current = k
    if "Align" in step:
        current = 5
    for k, (key, label) in enumerate(STAGES):
        rr = Rect(c.x, c.y + k * 44, c.w, 38)
        done = run.running and current is not None and k < current
        now = run.running and current == k
        ui.rect(rr, T.RED_SOFT if now else T.SURFACE, T.RADIUS_SM, T.RED if now else T.EDGE_SOFT)
        ui.circle((rr.x + 18, rr.cy), 10, T.GREEN if done else (T.RED if now else T.PANEL_3))
        ui.text(str(k + 1), (rr.x + 18, rr.cy), T.BG if (done or now) else T.TEXT_2, "label", anchor="center")
        ui.text(label, (rr.x + 38, rr.cy), T.TEXT if now else T.TEXT_2, "body_b" if now else "body", anchor="midleft")
    yy = c.y + len(STAGES) * 44 + 6
    if run.ok is not None and not run.running:
        ui.text(run.result, (c.x, yy), T.GREEN if run.ok else T.RED, "small", max_w=c.w)
    elif run.running:
        ui.text(step, (c.x, yy), T.TEXT_2, "small", max_w=c.w)
