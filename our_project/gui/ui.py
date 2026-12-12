"""Small immediate-mode widget layer for pygame.

Every frame, panels call widget functions (button, slider, number_field ...)
which draw themselves and return the user's interaction. All geometry is in
logical units (theme.W x theme.H) and scaled uniformly to the window, so the
layout stays proportional when the window is resized.
"""
from __future__ import annotations

from dataclasses import dataclass

import pygame

from our_project.gui import theme as T


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def r(self):
        return self.x + self.w

    @property
    def b(self):
        return self.y + self.h

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2

    def contains(self, p) -> bool:
        return self.x <= p[0] < self.r and self.y <= p[1] < self.b

    def inset(self, dx, dy=None) -> "Rect":
        dy = dx if dy is None else dy
        return Rect(self.x + dx, self.y + dy, self.w - 2 * dx, self.h - 2 * dy)

    def split_h(self, n: int, gap: float = 8) -> list["Rect"]:
        w = (self.w - gap * (n - 1)) / n
        return [Rect(self.x + i * (w + gap), self.y, w, self.h) for i in range(n)]

    def cols(self, weights, gap: float = 8) -> list["Rect"]:
        total = sum(weights)
        avail = self.w - gap * (len(weights) - 1)
        out, x = [], self.x
        for wgt in weights:
            w = avail * wgt / total
            out.append(Rect(x, self.y, w, self.h))
            x += w + gap
        return out


class Column:
    """Vertical layout cursor."""

    def __init__(self, rect: Rect, gap: float = 8):
        self.rect = rect
        self.y = rect.y
        self.gap = gap

    def row(self, h: float) -> Rect:
        r = Rect(self.rect.x, self.y, self.rect.w, h)
        self.y += h + self.gap
        return r

    def space(self, h: float):
        self.y += h

    @property
    def remaining(self) -> float:
        return self.rect.b - self.y


class UI:
    def __init__(self, window: pygame.Surface):
        self.window = window
        self.scale = 1.0
        self.offset = (0, 0)
        self._font_scale = None
        self.fonts: dict = {}
        self.icon_fonts: dict = {}
        self._text_cache: dict = {}
        self.mouse = (0, 0)
        self.clicked = False
        self.released = False
        self.mouse_down = False
        self.right_clicked = False
        self.wheel = 0
        self.active = None            # id being dragged
        self.focus = None             # id of text field being edited
        self.buffer = ""
        self._focus_rect = None
        self._commit = None
        self._cancel = None
        self.keys_down: list = []
        self.consumed_click = False
        self.tooltip = None

    # --- frame -------------------------------------------------------------
    def begin(self, events):
        w, h = self.window.get_size()
        self.scale = min(w / T.W, h / T.H)
        self.offset = ((w - T.W * self.scale) / 2, (h - T.H * self.scale) / 2)
        if self._font_scale != self.scale:
            self._font_scale = self.scale
            self.fonts = {}
            self.icon_fonts = {}
            self._text_cache = {}
        mx, my = pygame.mouse.get_pos()
        self.mouse = ((mx - self.offset[0]) / self.scale, (my - self.offset[1]) / self.scale)
        self.clicked = self.released = self.right_clicked = False
        self.wheel = 0
        self.keys_down = []
        self.consumed_click = False
        self._commit = None
        self.tooltip = None
        for e in events:
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                self.clicked = True
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 3:
                self.right_clicked = True
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                self.released = True
            elif e.type == pygame.MOUSEWHEEL:
                self.wheel += e.y
            elif e.type == pygame.KEYDOWN:
                self.keys_down.append(e)
        self.mouse_down = pygame.mouse.get_pressed()[0]
        if self.focus is not None:
            for e in self.keys_down:
                if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                    self._commit = self.focus
                elif e.key == pygame.K_ESCAPE:
                    self.focus = None
                    self.buffer = ""
                elif e.key == pygame.K_BACKSPACE:
                    self.buffer = self.buffer[:-1]
                elif e.unicode and e.unicode.isprintable() and len(self.buffer) < 40:
                    self.buffer += e.unicode
            if self.clicked and self._focus_rect is not None and not self._focus_rect.contains(self.mouse):
                self._commit = self.focus

    def end(self):
        if self.released:
            self.active = None
        if self._commit is not None and self._commit == self.focus:
            # Committed field was not drawn this frame (e.g. panel switched).
            self.focus = None
        if self.tooltip:
            text, pos = self.tooltip
            f = self.font("small")
            w = f.size(text)[0] / self.scale + 16
            r = Rect(min(pos[0] + 14, T.W - w - 4), pos[1] + 16, w, 24)
            self.rect(r, T.PANEL_3, 6, T.EDGE)
            self.text(text, (r.x + 8, r.cy), T.TEXT, "small", anchor="midleft")

    @property
    def typing(self) -> bool:
        return self.focus is not None

    # --- transforms / fonts ------------------------------------------------
    def P(self, x, y):
        return (round(self.offset[0] + x * self.scale), round(self.offset[1] + y * self.scale))

    def R(self, r: Rect) -> pygame.Rect:
        x, y = self.P(r.x, r.y)
        return pygame.Rect(x, y, max(1, round(r.w * self.scale)), max(1, round(r.h * self.scale)))

    def S(self, v) -> int:
        return max(1, round(v * self.scale))

    def font(self, style: str) -> pygame.font.Font:
        f = self.fonts.get(style)
        if f is None:
            size, semi = T.TYPE[style]
            name = T.FONT_SEMI if semi else T.FONT_UI
            f = pygame.font.SysFont(name, max(6, round(size * self.scale * 1.18)))
            self.fonts[style] = f
        return f

    def icon_font(self, size: int) -> pygame.font.Font:
        f = self.icon_fonts.get(size)
        if f is None:
            name = T.FONT_ICON if T.FONT_ICON in pygame.font.get_fonts() else T.FONT_ICON_FALLBACK
            f = pygame.font.SysFont(name, max(6, round(size * self.scale)))
            self.icon_fonts[size] = f
        return f

    # --- primitives ------------------------------------------------------------
    def rect(self, r: Rect, fill=None, radius=T.RADIUS, border=None, width=1):
        pr = self.R(r)
        rad = self.S(radius) if radius else 0
        if fill is not None:
            pygame.draw.rect(self.window, fill, pr, border_radius=rad)
        if border is not None:
            pygame.draw.rect(self.window, border, pr, width=self.S(width), border_radius=rad)

    def line(self, a, b, color=T.EDGE_SOFT, width=1):
        pygame.draw.line(self.window, color, self.P(*a), self.P(*b), self.S(width))

    def circle(self, c, radius, color, width=0):
        pygame.draw.circle(self.window, color, self.P(*c), self.S(radius), self.S(width) if width else 0)

    def _render(self, s, style, color, icon_size=None):
        key = (s, style, color, icon_size)
        surf = self._text_cache.get(key)
        if surf is None:
            f = self.icon_font(icon_size) if icon_size else self.font(style)
            surf = f.render(str(s), True, color)
            if len(self._text_cache) > 2500:
                self._text_cache.clear()
            self._text_cache[key] = surf
        return surf

    def text(self, s, pos, color=T.TEXT, style="body", anchor="topleft", max_w=None):
        s = str(s)
        if max_w is not None:
            f = self.font(style)
            limit = max_w * self.scale
            if f.size(s)[0] > limit:
                while s and f.size(s + "...")[0] > limit:
                    s = s[:-1]
                s += "..."
        surf = self._render(s, style, color)
        rect = surf.get_rect(**{anchor: self.P(*pos)})
        self.window.blit(surf, rect)
        return surf.get_width() / self.scale

    def text_width(self, s, style="body") -> float:
        return self.font(style).size(str(s))[0] / self.scale

    def icon(self, name, pos, color=T.TEXT, size=16, anchor="center"):
        glyph = T.ICON.get(name, name)
        surf = self._render(glyph, None, color, icon_size=size)
        self.window.blit(surf, surf.get_rect(**{anchor: self.P(*pos)}))

    # --- composite widgets ---------------------------------------------------------
    def card(self, r: Rect, title: str | None = None, subtitle: str | None = None, icon: str | None = None,
             accent=None) -> Rect:
        self.rect(r, T.PANEL, T.RADIUS, T.EDGE_SOFT)
        if title is None:
            return r.inset(16, 14)
        x = r.x + 16
        if icon:
            self.icon(icon, (x + 8, r.y + 22), accent or T.RED, 15)
            x += 24
        self.text(title.upper(), (x, r.y + 22), T.TEXT, "label", anchor="midleft")
        if subtitle:
            self.text(subtitle, (r.r - 16, r.y + 22), T.MUTED, "small", anchor="midright", max_w=r.w * 0.55)
        self.line((r.x + 1, r.y + 42), (r.r - 1, r.y + 42), T.EDGE_SOFT)
        return Rect(r.x + 16, r.y + 54, r.w - 32, r.h - 66)

    def hovered(self, r: Rect) -> bool:
        return r.contains(self.mouse)

    def button(self, r: Rect, label: str = "", kind: str = "default", icon: str | None = None,
               active: bool = False, enabled: bool = True, tip: str | None = None, style: str = "body_b") -> bool:
        hov = enabled and self.hovered(r)
        pressed = hov and self.mouse_down
        palette = {
            "default": (T.PANEL_2, T.PANEL_3, T.EDGE, T.TEXT),
            "primary": (T.RED_SOFT, (74, 30, 34), T.RED, T.TEXT),
            "solid": (T.RED, T.RED_HOVER, T.RED, (255, 255, 255)),
            "danger": (T.RED_DEEP, T.RED, T.RED, (255, 255, 255)),
            "success": (T.GREEN_SOFT, (26, 60, 42), T.GREEN, T.GREEN),
            "warn": (T.AMBER_SOFT, (70, 54, 24), T.AMBER, T.AMBER),
            "ghost": (None, T.PANEL_2, None, T.TEXT_2),
        }
        fill, fill_hov, border, fg = palette[kind]
        if active:
            fill, border, fg = (T.RED_SOFT, T.RED, T.TEXT) if kind in ("default", "ghost") else (fill_hov, border, fg)
        if not enabled:
            fill, border, fg = (T.SURFACE if fill is not None else None), T.EDGE_SOFT, T.FAINT
        f = fill_hov if hov else fill
        if pressed and f is not None:
            f = tuple(max(0, c - 10) for c in f)
        self.rect(r, f, T.RADIUS_SM, border if (border or active) else None)
        if icon and label:
            tw = self.text_width(label, style)
            total = tw + 22
            x0 = r.cx - total / 2
            self.icon(icon, (x0 + 7, r.cy), fg if enabled else T.FAINT, 14)
            self.text(label, (x0 + 22, r.cy), fg, style, anchor="midleft")
        elif icon:
            self.icon(icon, (r.cx, r.cy), fg, 16)
        else:
            self.text(label, (r.cx, r.cy), fg, style, anchor="center", max_w=r.w - 10)
        if hov and tip:
            self.tooltip = (tip, self.mouse)
        if hov and self.clicked and not self.consumed_click:
            self.consumed_click = True
            return True
        return False

    def segmented(self, r: Rect, options: list, value, style="body_b"):
        """options: list of (value, label). Returns the (possibly new) value."""
        self.rect(r, T.SURFACE, T.RADIUS_SM, T.EDGE_SOFT)
        parts = r.inset(3).split_h(len(options), 3)
        new = value
        for (val, label), pr in zip(options, parts):
            sel = val == value
            hov = self.hovered(pr)
            if sel:
                self.rect(pr, T.RED_SOFT, T.RADIUS_SM - 2, T.RED)
            elif hov:
                self.rect(pr, T.PANEL_2, T.RADIUS_SM - 2)
            self.text(label, (pr.cx, pr.cy), T.TEXT if sel else T.TEXT_2, style, anchor="center", max_w=pr.w - 6)
            if hov and self.clicked and not self.consumed_click:
                self.consumed_click = True
                new = val
        return new

    def pill(self, x, y, label, color, soft, icon_dot=True, h=26, style="label") -> float:
        w = self.text_width(label, style) + (30 if icon_dot else 18)
        r = Rect(x, y, w, h)
        self.rect(r, soft, h / 2, color)
        tx = x + 10
        if icon_dot:
            self.circle((x + 13, r.cy), 3.5, color)
            tx = x + 22
        self.text(label, (tx, r.cy), color, style, anchor="midleft")
        return w

    def progress(self, r: Rect, frac: float, color=T.RED):
        self.rect(r, T.SURFACE, r.h / 2, T.EDGE_SOFT)
        frac = max(0.0, min(1.0, frac))
        if frac > 0:
            self.rect(Rect(r.x, r.y, max(r.h, r.w * frac), r.h), color, r.h / 2)

    def slider(self, wid, r: Rect, value: float, lo: float, hi: float, enabled=True, marker=None,
               knob_at_value: bool = False) -> float:
        """Horizontal slider; returns new value. ``marker`` draws the measured value.
        ``knob_at_value``: while dragging, draw the knob at ``value`` (what the
        caller accepted last frame) rather than under the mouse, so a caller
        that refuses part of the drag keeps the knob where it really is."""
        track_y = r.cy
        x1, x2 = r.x + 8, r.r - 8
        frac = 0.0 if hi == lo else (value - lo) / (hi - lo)
        frac = max(0.0, min(1.0, frac))
        kx = x1 + frac * (x2 - x1)
        hov = enabled and r.contains(self.mouse)
        if enabled and hov and self.clicked and not self.consumed_click:
            self.active = wid
            self.consumed_click = True
        dragging = self.active == wid and enabled
        if dragging:
            f = (self.mouse[0] - x1) / (x2 - x1)
            if not knob_at_value:
                kx = x1 + max(0.0, min(1.0, f)) * (x2 - x1)
            value = lo + max(0.0, min(1.0, f)) * (hi - lo)
        self.rect(Rect(x1, track_y - 3, x2 - x1, 6), T.TRACK, 3)
        col = T.RED if enabled else T.FAINT
        self.rect(Rect(x1, track_y - 3, max(6, kx - x1), 6), col, 3)
        if marker is not None and hi != lo:
            mf = max(0.0, min(1.0, (marker - lo) / (hi - lo)))
            mx = x1 + mf * (x2 - x1)
            self.line((mx, track_y - 9), (mx, track_y + 9), T.GREEN, 2)
        self.circle((kx, track_y), 8 if (hov or dragging) else 7, T.TEXT if enabled else T.FAINT)
        self.circle((kx, track_y), 4.5, col)
        return value

    def number_field(self, wid, r: Rect, value: float, fmt: str = "{:+.3f}", enabled=True,
                     suffix: str = "") -> tuple[float, bool]:
        """Click to edit; Enter/Tab/click-away commits. Returns (value, committed)."""
        editing = self.focus == wid
        hov = enabled and self.hovered(r)
        committed = False
        if editing and self._commit == wid:
            try:
                value = float(self.buffer.strip())
                committed = True
            except ValueError:
                pass
            self.focus = None
            self._focus_rect = None
            editing = False
        elif enabled and hov and self.clicked and not self.consumed_click and not editing:
            if self.focus is not None and self.focus != wid:
                pass  # previous field commits via click-away handling next frame
            self.focus = wid
            self.buffer = fmt.format(value).replace("+", "")
            self._focus_rect = r
            self.consumed_click = True
            editing = True
        fill = T.RED_SOFT if editing else (T.PANEL_3 if hov else T.SURFACE)
        border = T.RED if editing else (T.EDGE if enabled else T.EDGE_SOFT)
        self.rect(r, fill, T.RADIUS_SM, border)
        if editing:
            self._focus_rect = r
            shown = self.buffer + ("|" if (pygame.time.get_ticks() // 500) % 2 == 0 else " ")
            self.text(shown, (r.r - 10, r.cy), T.TEXT, "mono", anchor="midright")
        else:
            self.text(fmt.format(value) + suffix, (r.r - 10, r.cy), T.TEXT if enabled else T.FAINT, "mono",
                      anchor="midright")
        return value, committed

    def text_field(self, wid, r: Rect, value: str, placeholder: str = "") -> tuple[str, bool]:
        editing = self.focus == wid
        committed = False
        if editing and self._commit == wid:
            value = self.buffer
            committed = True
            self.focus = None
            self._focus_rect = None
            editing = False
        elif self.hovered(r) and self.clicked and not self.consumed_click and not editing:
            self.focus = wid
            self.buffer = value
            self._focus_rect = r
            self.consumed_click = True
            editing = True
        self.rect(r, T.RED_SOFT if editing else T.SURFACE, T.RADIUS_SM, T.RED if editing else T.EDGE)
        if editing:
            self._focus_rect = r
            shown = self.buffer + ("|" if (pygame.time.get_ticks() // 500) % 2 == 0 else " ")
            self.text(shown, (r.x + 10, r.cy), T.TEXT, "body", anchor="midleft", max_w=r.w - 20)
        elif value:
            self.text(value, (r.x + 10, r.cy), T.TEXT, "body", anchor="midleft", max_w=r.w - 20)
        else:
            self.text(placeholder, (r.x + 10, r.cy), T.FAINT, "body", anchor="midleft", max_w=r.w - 20)
        return value, committed

    def kv(self, x, y, key, value, w, color=T.TEXT, style="body_b"):
        self.text(key, (x, y), T.MUTED, "small", anchor="midleft")
        self.text(value, (x + w, y), color, style, anchor="midright")

    def label(self, s, pos, color=T.MUTED):
        return self.text(s.upper(), pos, color, "label")
