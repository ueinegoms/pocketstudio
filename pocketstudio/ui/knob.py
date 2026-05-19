"""
Click-lock drag knob widget.

Usage
-----
    knob = Knob(cx=100, cy=100, radius=22, label='ROOM',
                param='rev_room', vmin=0.0, vmax=1.0, default=0.5,
                color=theme.ACCENT)

    # in event loop:
    knob.handle_event(event)

    # in draw loop:
    knob.draw(surface)

    # to read current value:
    knob.value

    # to push real-time changes from automation replay or external set:
    knob.set_value(v)
"""
from __future__ import annotations
import math
import pygame
from . import theme

START_ANGLE = math.radians(225)   # bottom-left, CCW
END_ANGLE   = math.radians(-45)   # bottom-right
ARC_SPAN    = 2 * math.pi - math.radians(90)   # 270°

DRAG_PIXELS_FULL = 150   # pixels of drag for full range


class Knob:
    def __init__(
        self,
        cx: int, cy: int,
        radius: int,
        label: str,
        param: str,
        vmin: float, vmax: float, default: float,
        color: tuple = None,
    ) -> None:
        self.cx, self.cy = cx, cy
        self.radius = radius
        self.label  = label
        self.param  = param
        self.vmin   = vmin
        self.vmax   = vmax
        self.color  = color or theme.ACCENT
        self._value = float(default)

        self.locked    = False   # True when mouse is grabbed
        self._lock_v   = 0.0     # value at moment of lock
        self._accum_dy = 0.0     # accumulated relative Y drag (up = negative rel[1])

        # Callback: called with (param, value) whenever value changes
        self.on_change = None

    # ---------------------------------------------------------------- value

    @property
    def value(self) -> float:
        return self._value

    def set_value(self, v: float) -> None:
        self._value = max(self.vmin, min(self.vmax, float(v)))

    def _normalised(self) -> float:
        r = self.vmax - self.vmin
        if r == 0:
            return 0.0
        return (self._value - self.vmin) / r

    # ---------------------------------------------------------------- events

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Return True if this knob consumed the event."""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.locked:
                # Any click anywhere unlocks — release mouse grab and show cursor
                self.locked = False
                pygame.event.set_grab(False)
                pygame.mouse.set_visible(True)
                return True
            else:
                dx = event.pos[0] - self.cx
                dy = event.pos[1] - self.cy
                if dx * dx + dy * dy <= (self.radius + 6) ** 2:
                    self.locked    = True
                    self._lock_v   = self._value
                    self._accum_dy = 0.0
                    # Grab mouse to window: prevents Hyprland focus-stealing
                    # while the cursor is invisible and we're reading relative motion.
                    pygame.event.set_grab(True)
                    pygame.mouse.set_visible(False)
                    return True

        if event.type == pygame.MOUSEMOTION and self.locked:
            # Use relative delta — cursor is hidden so absolute pos is meaningless
            self._accum_dy -= event.rel[1]   # rel[1] negative = up = increase
            span  = self.vmax - self.vmin
            new_v = max(self.vmin, min(self.vmax,
                        self._lock_v + self._accum_dy / DRAG_PIXELS_FULL * span))
            if abs(new_v - self._value) > 1e-6:
                self._value = new_v
                if self.on_change:
                    self.on_change(self.param, self._value)
            return True

        return False

    # ---------------------------------------------------------------- draw

    def draw(self, surf: pygame.Surface) -> None:
        cx, cy, r = self.cx, self.cy, self.radius

        # ---- outer ring (track) ----
        _draw_arc(surf, theme.PANEL_DARK, cx, cy, r + 4, START_ANGLE, END_ANGLE, 3)

        # ---- filled arc (value) ----
        norm  = self._normalised()
        angle = START_ANGLE - norm * ARC_SPAN
        _draw_arc(surf, self.color, cx, cy, r + 4, START_ANGLE, angle, 3)

        # ---- knob body ----
        pygame.draw.circle(surf, theme.PANEL, (cx, cy), r)
        pygame.draw.circle(surf, theme.BORDER, (cx, cy), r, 1)

        # ---- indicator line ----
        ind_angle = START_ANGLE - norm * ARC_SPAN
        ix = cx + int((r - 4) * math.cos(ind_angle))
        iy = cy - int((r - 4) * math.sin(ind_angle))
        pygame.draw.line(surf, self.color if not self.locked else theme.WHITE,
                         (cx, cy), (ix, iy), 2)

        # ---- lock dot ----
        if self.locked:
            pygame.draw.circle(surf, theme.WHITE, (cx, cy), 3)

        # ---- label ----
        font  = theme.get_font(9)
        label = font.render(self.label, True, theme.TEXT_DIM if not self.locked else theme.TEXT)
        lw, lh = label.get_size()
        surf.blit(label, (cx - lw // 2, cy + r + 5))

        # ---- value readout (when locked) ----
        if self.locked:
            val_s = f'{self._value:.2f}'
            vsurf = theme.get_font(9, bold=True).render(val_s, True, theme.LCD)
            vw, vh = vsurf.get_size()
            surf.blit(vsurf, (cx - vw // 2, cy - r - vh - 3))


# ---------------------------------------------------------------------------

def _draw_arc(
    surf: pygame.Surface,
    color: tuple,
    cx: int, cy: int, r: int,
    start: float, end: float,
    width: int,
) -> None:
    """Draw an arc using line segments (pygame.draw.arc has poor anti-aliasing)."""
    # Normalise direction: we sweep clockwise from start to end.
    steps = max(16, int(abs(start - end) / (math.pi / 180) * 0.5))
    pts   = []
    # pygame angles: 0=right, CCW is positive in math convention.
    # We subtract to convert from math-CCW to draw-CW sweep.
    for i in range(steps + 1):
        t   = i / steps
        a   = start - t * (start - end)
        px  = cx + int(r * math.cos(a))
        py  = cy - int(r * math.sin(a))
        pts.append((px, py))
    if len(pts) >= 2:
        pygame.draw.lines(surf, color, False, pts, width)
