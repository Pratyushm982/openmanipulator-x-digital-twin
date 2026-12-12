"""Manual joint control, Cartesian control and workspace pages."""
from __future__ import annotations

import math

import numpy as np
import pygame

from our_project.core import kinematics as K
from our_project.core import workspace as WS
from our_project.gui import theme as T
from our_project.gui.ui import Column, Rect


# --- Manual ------------------------------------------------------------------------

def manual(app, ui, r: Rect):
    s, arm = app.session, app.arm
    top_h = 452
    c = ui.card(Rect(r.x, r.y, r.w, top_h), "Joint control", None, "manual")
    q = arm.measured()
    locked = arm.estopped or arm.busy
    col = Column(c, 8)
    for i, spec in enumerate(s.cfg.joints):
        row = col.row(70)
        lo, hi = spec.limits
        within = lo - 1e-3 <= q[i] <= hi + 1e-3
        ui.circle((row.x + 4, row.y + 11), 3.5, T.GREEN if within else T.RED)
        ui.text(spec.label.upper(), (row.x + 14, row.y + 11), T.TEXT, "body_b", anchor="midleft")
        if arm.blocked_show[i] > 0:
            ui.text("BLOCKED - contact", (row.x + 104, row.y + 11), T.AMBER, "caption", anchor="midleft")
        else:
            ui.text(f"{spec.motor}  |  ID {spec.dxl_id}", (row.x + 104, row.y + 11), T.FAINT, "caption",
                    anchor="midleft")
        unit = "rad" if spec.unit == "rad" else "m"
        fmt = "{:+.3f}" if spec.unit == "rad" else "{:+.4f}"
        meas = f"meas {q[i]:+.3f}" if spec.unit == "rad" else f"gap {arm.io.gripper_gap()*1000:.1f} mm"
        ui.text(meas, (row.r - 128, row.y + 11), T.MUTED, "small", anchor="midright")
        val, done = ui.number_field(("jt", i), Rect(row.r - 118, row.y - 2, 118, 26), arm.targets[i], fmt,
                                    enabled=not locked, suffix=f" {unit}")
        if done:
            arm.set_target(i, val)
        sr = Rect(row.x, row.y + 30, row.w, 24)
        v = ui.slider(("joint", i), sr, arm.targets[i], lo, hi, enabled=not locked, marker=q[i],
                      knob_at_value=True)
        if ui.active == ("joint", i):
            arm.set_target(i, v)
        ui.text(f"{lo:+.2f}", (row.x + 8, row.y + 58), T.FAINT, "caption")
        ui.text(f"{hi:+.2f}", (row.r - 8, row.y + 58), T.FAINT, "caption", anchor="topright")
    if locked:
        msg = "E-STOP active - press RESUME." if arm.estopped else "Automated motion running - press STOP to take manual control."
        ui.text(msg, (c.x, c.b - 4), T.AMBER, "small")

    y = r.y + top_h + 12
    left, right = Rect(r.x, y, r.w, r.b - y).split_h(2, 12)
    c = ui.card(left, "Keyboard jog", None, "manual")
    arm_mode = ui.segmented(Rect(c.x, c.y, c.w, 32), [(None, "Off"), (1, "Mode 1"), (2, "Mode 2")], arm.mode)
    if arm_mode != arm.mode:
        arm.set_mode(arm_mode)
    hints = {None: ["Keyboard jog disabled."],
             1: ["Q / W   base        E / R   shoulder", "A / S   elbow       D / F   wrist", "T / G   gripper"],
             2: ["Hold 1-5 to select a joint,", "then use the arrow keys.",
                 f"Selected: {s.cfg.joints[arm.selected_joint].label if arm.selected_joint is not None else '-'}"]}
    for k, line in enumerate(hints[arm.mode]):
        ui.text(line, (c.x, c.y + 44 + k * 19), T.TEXT_2, "small")
    ui.text("Space = E-STOP   |   Esc = stop motion", (c.x, c.b - 14), T.FAINT, "caption")

    c = ui.card(right, "Poses & gripper", None, "home")
    rows = Column(c, 8)
    b1, b2, b3 = rows.row(34).split_h(3, 8)
    for b, name in ((b1, "home"), (b2, "ready"), (b3, "zero")):
        if ui.button(b, name.title(), enabled=not arm.estopped, icon="home" if name == "home" else None):
            arm.stop_motion(silent=True)
            arm.go_pose(s.cfg.poses[name], f"Move to {name}", owner="home" if name == "home" else "motion")
    g1, g2 = rows.row(34).split_h(2, 8)
    if ui.button(g1, "Open gripper", enabled=not locked):
        arm.set_gripper(False)
    if ui.button(g2, "Close gripper", enabled=not locked):
        arm.set_gripper(True)


# --- Cartesian ----------------------------------------------------------------------

PITCHES = [("auto", "Auto"), ("down", "Down 90"), ("45", "45 deg"), ("level", "Level")]
PITCH_VAL = {"auto": None, "down": K.PITCH_DOWN, "45": math.radians(45), "level": 0.0}


def cartesian(app, ui, r: Rect):
    s, arm = app.session, app.arm
    top = Rect(r.x, r.y, r.w, 360)
    c = ui.card(top, "Cartesian target", "world frame, metres", "cartesian")
    col = Column(c, 10)
    row = col.row(54)
    for i, (lab, rr) in enumerate(zip("XYZ", row.split_h(3, 12))):
        ui.text(lab, (rr.x, rr.y), T.RED, "body_b")
        v, done = ui.number_field(("cart", i), Rect(rr.x, rr.y + 20, rr.w, 32), app.cart[i], "{:+.4f}")
        if done:
            app.cart[i] = v
    row = col.row(18)
    ui.label("Gripper angle", (row.x, row.y))
    ui.label("Path", (row.x + row.w * 0.6 + 6, row.y))
    row = col.row(32)
    a, b = row.cols([6, 4], 12)
    app.cart_pitch = ui.segmented(a, PITCHES, app.cart_pitch)
    app.cart_path = ui.segmented(b, [("joint", "Joint (fast)"), ("line", "Straight line")], app.cart_path)
    row = col.row(18)
    ui.label("Quick targets", (row.x, row.y))
    row = col.row(30)
    presets = []
    for name, obj in s.world.objects.items():
        presets.append((obj.label.split()[-1].title(), s.world.object_pos(name) + [0, 0, 0.06]))
    for spot in sorted(s.world.spots)[:7 - len(presets)]:
        presets.append((f"Spot {spot}", s.world.spots[spot] + [0, 0, 0.07]))
    cells = row.split_h(len(presets), 6)
    for (lab, p), cell in zip(presets, cells):
        if ui.button(cell, lab, style="small", tip=("Point above the spot pad" if lab.startswith("Spot") else f"6 cm above the {lab.lower()}")):
            app.cart = [float(v) for v in p]
    row = col.row(46)
    local = arm.to_local(app.cart)
    reach = WS.describe_reach(local)
    if ui.button(row, "SOLVE & MOVE", "solid", "play", enabled=not arm.estopped and not arm.busy):
        ok, msg = arm.move_to_xyz(app.cart, PITCH_VAL[app.cart_pitch], straight=app.cart_path == "line")
        app.cart_msg = (msg, "ok" if ok else "error")
        app.notify(f"Cartesian: {msg}", "ok" if ok else "error")
    row = col.row(20)
    ok_reach = not reach.startswith("Outside")
    ui.icon("check" if ok_reach else "warn", (row.x + 7, row.cy), T.GREEN if ok_reach else T.AMBER, 13)
    ui.text(reach, (row.x + 22, row.cy), T.GREEN if ok_reach else T.AMBER, "small", anchor="midleft")
    row = col.row(20)
    msg, lvl = app.cart_msg
    ui.text(msg, (row.x, row.cy), T.LEVEL_COLORS[lvl], "small", anchor="midleft", max_w=row.w)

    y = top.b + 12
    c = ui.card(Rect(r.x, y, r.w, r.b - y), "Nudge tool (straight line)", None, "cartesian")
    app.cart_step = ui.segmented(Rect(c.x, c.y, min(c.w, 300), 30),
                                 [(0.005, "5 mm"), (0.01, "1 cm"), (0.02, "2 cm")], app.cart_step)
    grid = Rect(c.x, c.y + 42, c.w, 84)
    bw = (grid.w - 40) / 6
    labels = [("-X", (-1, 0, 0)), ("+X", (1, 0, 0)), ("-Y", (0, -1, 0)), ("+Y", (0, 1, 0)), ("-Z", (0, 0, -1)),
              ("+Z", (0, 0, 1))]
    for k, (lab, d) in enumerate(labels):
        rr = Rect(grid.x + k * (bw + 8), grid.y, bw, 40)
        if ui.button(rr, lab, enabled=not arm.estopped and not arm.busy):
            p = arm.tcp_world() + app.cart_step * np.array(d, dtype=float)
            ok, msg = arm.move_to_xyz(p, straight=True, keep_pitch=True)
            app.cart = [float(v) for v in p]
            app.cart_msg = (msg, "ok" if ok else "error")


# --- Workspace ------------------------------------------------------------------------

PICK_COL = (34, 92, 58)          # auto pick, gripper straight down
TILT_COL = (30, 66, 52)          # auto pick, gripper tilted
REACH_COL = (30, 46, 72)


def _map_transform(rect: Rect, xr, yr):
    """World (x, y) -> screen inside rect (top view: +X up, +Y left)."""
    sx = rect.h / (xr[1] - xr[0])
    sy = rect.w / (yr[1] - yr[0])
    s = min(sx, sy)
    cx = rect.cx
    cy = rect.cy

    def f(x, y):
        return (cx - (y - (yr[0] + yr[1]) / 2) * s, cy - (x - (xr[0] + xr[1]) / 2) * s)

    def inv(px, py):
        return ((xr[0] + xr[1]) / 2 - (py - cy) / s, (yr[0] + yr[1]) / 2 - (px - cx) / s)
    return f, inv, s


def workspace(app, ui, r: Rect):
    s = app.session
    data = app.ensure_workspace()
    top_h = r.h - 152
    left, right = Rect(r.x, r.y, r.w, top_h).cols([3, 2], 12)

    # Top view.
    c = ui.card(left, "Top view", None, "workspace")
    area = Rect(c.x, c.y, c.w, c.h - 24)
    ui.rect(area, T.SURFACE, T.RADIUS_SM)
    R = data["reach_r"]
    xr = (-0.19 - R - 0.02, 0.19 + R + 0.02) if app.dual else (-R - 0.01, R + 0.03)
    yr = (-R - 0.02, R + 0.02)
    f, inv, scale = _map_transform(area.inset(8), xr, yr)
    for p in data["reach"]:
        ui.circle(f(p[0], p[1]), R * scale, REACH_COL)
    for p in data["reach"]:
        ui.circle(f(p[0], p[1]), data["pick_tilt"] * scale, TILT_COL)
    for p in data["reach"]:
        ui.circle(f(p[0], p[1]), data["pick_down"] * scale, PICK_COL)
    for a in s.arms.values():
        bx, by = f(*a.io.base_pos[:2])
        ui.circle((bx, by), 9, T.PANEL_3)
        ui.circle((bx, by), 9, T.EDGE, 1)
        ui.text(a.label[-1], (bx, by), T.TEXT_2, "caption", anchor="center")
    for name, p in s.world.spots.items():
        px, py = f(p[0], p[1])
        ui.rect(Rect(px - 0.024 * scale, py - 0.024 * scale, 0.048 * scale, 0.048 * scale), None, 3, T.TEXT_2)
        ui.text(name, (px + 0.03 * scale, py - 0.03 * scale), T.MUTED, "caption")
    for name, obj in s.world.objects.items():
        p = s.world.object_pos(name)
        px, py = f(p[0], p[1])
        if obj.kind == "sphere":
            ui.circle((px, py), obj.half_size * scale, obj.color)
        else:
            hs = obj.half_size * scale
            ui.rect(Rect(px - hs, py - hs, 2 * hs, 2 * hs), obj.color, 2)
    tp = app.arm.tcp_world()
    tx, ty = f(tp[0], tp[1])
    ui.line((tx - 8, ty), (tx + 8, ty), T.RED, 2)
    ui.line((tx, ty - 8), (tx, ty + 8), T.RED, 2)
    ui.text("click = set target", (area.x + 8, area.y + 6), T.FAINT, "caption")
    if ui.hovered(area) and ui.clicked and not ui.consumed_click:
        ui.consumed_click = True
        wx, wy = inv(*ui.mouse)
        app.cart = [wx, wy, s.cfg.grasp["fingertip_clearance_z"] + s.cfg.grasp["approach_height"]]
        app.page = "cartesian"
        app.cart_msg = (f"Target set from workspace map: ({wx:+.3f}, {wy:+.3f}).", "info")
    leg = Rect(c.x, c.b - 16, c.w, 16)
    x = leg.x
    for col, name in ((PICK_COL, "pick: straight down"), (TILT_COL, "pick: tilted"), (REACH_COL, "reach only")):
        ui.rect(Rect(x, leg.cy - 5, 10, 10), col, 2)
        x += 30 + ui.text(name, (x + 16, leg.cy), T.MUTED, "caption", anchor="midleft")
    ui.text("+ tool", (leg.r - 4, leg.cy), T.RED, "caption", anchor="midright")

    # Side view (reach vs height).
    c = ui.card(right, "Side view - reach", None, "workspace")
    area = Rect(c.x, c.y, c.w, c.h - 24)
    ui.rect(area, T.SURFACE, T.RADIUS_SM)
    key = ("side", round(area.w), round(area.h), ui.scale)
    surf = app.ws_cache.get(key)
    cl = data["cloud_local"]
    rr = np.hypot(cl[:, 0] - K.BASE_X, cl[:, 1])
    zz = cl[:, 2]
    rmax, zmin, zmax = 0.42, -0.02, 0.48
    inner = area.inset(10)
    sc = min(inner.w / rmax, inner.h / (zmax - zmin))

    def side(rv, zv):
        return inner.x + rv * sc, inner.b - (zv - zmin) * sc
    if surf is None:
        pr = ui.R(area)
        surf = pygame.Surface((pr.w, pr.h), pygame.SRCALPHA)
        for rv, zv in zip(rr[::2], zz[::2]):
            x, y = side(rv, zv)
            px, py = ui.P(x, y)
            surf.fill((70, 140, 220, 150), (px - pr.x, py - pr.y, max(1, ui.S(2)), max(1, ui.S(2))))
        app.ws_cache[key] = surf
    ui.window.blit(surf, ui.R(area))
    x0, y0 = side(0, 0)
    ui.line((x0, y0), (inner.r, y0), T.EDGE, 1)
    ui.text("table", (inner.r - 2, y0 - 2), T.FAINT, "caption", anchor="bottomright")
    p, pitch = app.arm.tcp_local()
    x, y = side(math.hypot(p[0] - K.BASE_X, p[1]), p[2])
    ui.circle((x, y), 5, T.RED)
    ui.text(f"max reach {data['reach_r']:.3f} m", (c.x, c.b - 8), T.MUTED, "caption", anchor="midleft")

    # Controls.
    c = ui.card(Rect(r.x, r.y + top_h + 12, r.w, 140), "3D overlays", None, "camera")
    a, b, d = Rect(c.x, c.y, c.w, 32).split_h(3, 8)
    if ui.button(a, "Zones in 3D: " + ("ON" if app.viewer.show_grid else "OFF"), active=app.viewer.show_grid):
        app.viewer.show_grid = not app.viewer.show_grid
    if ui.button(b, "Reach cloud in 3D: " + ("ON" if app.viewer.show_cloud else "OFF"), active=app.viewer.show_cloud):
        app.viewer.show_cloud = not app.viewer.show_cloud
    if ui.button(d, "Path trace: " + ("ON" if app.viewer.show_trace else "OFF"), active=app.viewer.show_trace):
        app.viewer.show_trace = not app.viewer.show_trace
    ui.text(f"Auto pick & place: straight down to {data['pick_down']*100:.0f} cm, "
            f"gripper tilted out to {data['pick_tilt']*100:.0f} cm.", (c.x, c.y + 46), T.TEXT_2, "small", max_w=c.w)
    ui.text("Blue: reachable only above the table (arm stretched out).", (c.x, c.y + 66), T.TEXT_2, "small",
            max_w=c.w)
