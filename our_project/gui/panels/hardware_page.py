"""Hardware page: operating mode, motor map with live feedback, DYNAMIXEL link.

The link is mock-tested only; the page says so explicitly."""
from __future__ import annotations

import math

from our_project.backends.dynamixel import decode_hw_error
from our_project.gui import theme as T
from our_project.gui.ui import Column, Rect

MODE_DESC = {
    "SIMULATION": "MuJoCo only. Nothing is sent to motors.",
    "HARDWARE": "The real arm follows the model while torque is ON (slowed to the speed below).",
    "TWIN": "The real arm drives the model. Torque OFF = move it by hand.",
}


def draw(app, ui, r: Rect):
    s = app.session
    hw = app.hw
    top = Rect(r.x, r.y, r.w, 184)
    c = ui.card(top, "Operating mode", None, "hardware")
    modes = [("SIMULATION", "Simulation"), ("HARDWARE", "Hardware"), ("TWIN", "Digital twin (mirror)")]
    new = ui.segmented(Rect(c.x, c.y, c.w, 34), modes, app.mode)
    if new != app.mode:
        hw.set_mode(new)
    ui.text(MODE_DESC[app.mode], (c.x, c.y + 44), T.TEXT_2, "small", max_w=c.w)
    ui.text("Validation: sim-tested  |  DYNAMIXEL link mock-tested only  |  not yet run on our arm",
            (c.x, c.y + 64), T.AMBER, "caption", max_w=c.w)
    row = Rect(c.x, c.y + 86, c.w, 30)
    a, b = row.cols([2, 3], 12)
    ui.text("Motion speed with real motors", (a.x, a.cy), T.TEXT_2, "small", anchor="midleft", max_w=a.w)
    speed = ui.segmented(b, [(0.25, "25%"), (0.5, "50%"), (0.75, "75%")], hw.speed_scale, "small")
    if speed != hw.speed_scale:
        hw.set_speed_scale(speed)

    y = top.b + 12
    left, right = Rect(r.x, y, r.w, r.b - y).cols([11, 9], 12)
    _motors(app, ui, left)
    _connection(app, ui, right)


def _motors(app, ui, r: Rect):
    s = app.session
    hw = app.hw
    c = ui.card(r, "Motors", "config/openx_arm.json", "bolt")
    cols = (("JOINT", 0), ("MOTOR", 78), ("ID", 142), ("LIVE", 168), ("STATE", 244))
    for txt, x in cols:
        ui.text(txt, (c.x + x, c.y + 6), T.FAINT, "label", anchor="midleft")
    link = hw.link if hw.connected else None
    present = link.present() if link else None
    errors = dict(link.state.errors) if link else {}
    for k, j in enumerate(s.cfg.joints):
        rr = Rect(c.x, c.y + 20 + k * 36, c.w, 32)
        ui.rect(rr, T.SURFACE, T.RADIUS_SM, T.RED if j.dxl_id in errors else None)
        ui.text(j.label, (rr.x + 8, rr.cy), T.TEXT, "body", anchor="midleft")
        ui.text(j.motor.split("-")[0], (rr.x + 78, rr.cy), T.TEXT_2, "small", anchor="midleft")
        ui.text(str(j.dxl_id), (rr.x + 142, rr.cy), T.TEXT_2, "mono", anchor="midleft")
        if present is not None:
            v = present[k]
            txt = f"{v * 1000:+.1f} mm" if j.key == "gripper" else f"{math.degrees(v):+.1f} deg"
            ui.text(txt, (rr.x + 168, rr.cy), T.TEXT, "mono", anchor="midleft")
        else:
            ui.text("-", (rr.x + 168, rr.cy), T.FAINT, "mono", anchor="midleft")
        if j.dxl_id in errors:
            if ui.button(Rect(rr.r - 74, rr.y + 4, 68, 24), "Reboot", "danger", style="small",
                         tip=f"{decode_hw_error(errors[j.dxl_id])}: reboot ID {j.dxl_id} and restore its settings. "
                             "Only after the cause (jam, overload) is cleared."):
                hw.recover(j.dxl_id)
        elif link:
            ui.text("torque" if link.torque_on else "free", (rr.x + 244, rr.cy),
                    T.GREEN if link.torque_on else T.MUTED, "small", anchor="midleft")
        else:
            ui.text("offline", (rr.x + 244, rr.cy), T.FAINT, "small", anchor="midleft")
    ui.text("All joints: DYNAMIXEL XM430-W350-T", (c.x, c.y + 206), T.FAINT, "caption")


def _connection(app, ui, r: Rect):
    s = app.session
    hw = app.hw
    c = ui.card(r, "Connection", "U2D2 + Power Hub", "power")
    col = Column(c, 8)
    row = col.row(30)
    if not hw.connected:
        hw.bus_kind = ui.segmented(row, [("mock", "Mock bus"), ("u2d2", "U2D2")], hw.bus_kind, "small")
    else:
        ui.kv(row.x, row.cy, "Bus", "Mock bus (no hardware)" if hw.bus_kind == "mock" else f"U2D2 {hw.port}",
              row.w)
    row = col.row(30)
    if hw.bus_kind == "u2d2" and not hw.connected:
        a, b = row.cols([2, 3], 8)
        ui.text("Port", (a.x, a.cy), T.TEXT_2, "small", anchor="midleft")
        hw.port, _ = ui.text_field("hw_port", b, hw.port, "COM3")
    else:
        hwc = s.cfg.hardware
        ui.kv(row.x, row.cy, "Baud / protocol", f"{hwc.get('baudrate')} / {hwc.get('protocol')}", row.w)
    row = col.row(36)
    if not hw.connected:
        if ui.button(row, "Connect", "primary", "power",
                     tip="Opens the port, pings IDs 11-15, checks motor models, configures them with torque OFF"):
            hw.connect()
    else:
        a, b = row.cols([1, 1], 8)
        if hw.torque_on:
            if ui.button(a, "Torque OFF", "warn", "power"):
                hw.set_torque(False)
        elif ui.button(a, "Torque ON", "danger", "power",
                       tip="Reads the present pose first and syncs the model to it - enabling torque never moves the arm"):
            hw.set_torque(True)
        if ui.button(b, "Disconnect", "default", "link"):
            hw.disconnect()
    row = col.row(22)
    ui.kv(row.x, row.cy, "Bound arm", s.arms[hw.arm_name].label, row.w)
    if hw.connected:
        row = col.row(22)
        ui.kv(row.x, row.cy, "I/O loop", f"{hw.link.state.loop_hz:.0f} Hz", row.w)
    row = col.row(20)
    ui.text("STATUS", (row.x, row.cy), T.FAINT, "label", anchor="midleft")
    lines = _wrap_text(ui, hw.status, c.w, "small")
    for k, line in enumerate(lines[:4]):
        lvl = hw.link.status_level if hw.link else "info"
        ui.text(line, (c.x, col.y + k * 17), T.LEVEL_COLORS.get(lvl, T.TEXT_2), "small")


def _wrap_text(ui, text, width, style):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if ui.text_width(t, style) > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines
