"""Visual identity: charcoal/black surfaces with a signal-red accent.

Palette kept from the original dashboard, extended into a consistent scale.
Spacing follows an 8 px grid; type uses Segoe UI (+ Segoe Fluent Icons).
"""
BG = (12, 13, 16)
SURFACE = (19, 21, 25)
PANEL = (24, 27, 32)
PANEL_2 = (31, 35, 41)
PANEL_3 = (38, 43, 50)
EDGE = (46, 51, 59)
EDGE_SOFT = (36, 40, 47)
TRACK = (55, 61, 70)

TEXT = (234, 237, 241)
TEXT_2 = (170, 177, 187)
MUTED = (122, 130, 141)
FAINT = (82, 89, 99)

RED = (236, 56, 56)
RED_HOVER = (248, 84, 84)
RED_SOFT = (58, 26, 29)
RED_DEEP = (150, 28, 32)
GREEN = (60, 212, 118)
GREEN_SOFT = (20, 46, 33)
AMBER = (242, 178, 64)
AMBER_SOFT = (56, 43, 20)
BLUE = (88, 160, 255)
BLUE_SOFT = (22, 36, 58)

LEVEL_COLORS = {"info": TEXT_2, "ok": GREEN, "warn": AMBER, "error": RED}

# Layout (logical pixels; the window scales uniformly).
W, H = 1240, 800
HEADER_H = 64
STATUS_H = 30
RAIL_W = 184
RIGHT_W = 372
GAP = 16
RADIUS = 10
RADIUS_SM = 7

FONT_UI = "segoeui"
FONT_SEMI = "segoeuisemibold"
FONT_ICON = "segoefluenticons"
FONT_ICON_FALLBACK = "segoemdl2assets"

# Type scale: name -> (size, semibold)
TYPE = {
    "caption": (11, False),
    "small": (12, False),
    "body": (13, False),
    "body_b": (13, True),
    "label": (11, True),
    "h3": (14, True),
    "h2": (17, True),
    "h1": (22, True),
    "metric": (20, True),
    "metric_sm": (15, True),
    "mono": (13, False),
}

# Segoe Fluent Icons code points.
ICON = {
    "manual": "", "cartesian": "", "workspace": "", "waypoints": "",
    "teach": "", "pick": "", "scene": "", "demos": "", "dual": "",
    "hardware": "", "home": "", "play": "", "pause": "", "stop": "",
    "record": "", "save": "", "open": "", "add": "", "delete": "",
    "remove": "", "reset": "", "target": "", "check": "", "warn": "",
    "error": "", "info": "", "robot": "", "bolt": "", "up": "",
    "down": "", "camera": "", "grip": "", "power": "", "link": "",
}
