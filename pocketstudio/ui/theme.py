"""Visual constants — Pocket Operator style."""
import pygame

# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
BG          = (15,  15,  18)
PANEL       = (22,  22,  28)
PANEL_DARK  = (10,  10,  13)
BORDER      = (40,  40,  50)
ACCENT      = (255, 102,  0)     # orange
ACCENT_DIM  = (120,  50,  0)
LCD         = (126, 200,  80)    # phosphor green
LCD_DIM     = ( 40,  80,  20)
RED         = (220,  50,  50)
TEXT        = (200, 200, 210)
TEXT_DIM    = ( 80,  80,  95)
WHITE       = (240, 240, 245)
TRACK_COLS  = [
    (255, 100,  50),   # T1 orange
    ( 80, 200, 255),   # T2 cyan
    (255, 220,  40),   # T3 yellow
    (160, 120, 255),   # T4 violet
    ( 60, 220, 130),   # T5 green
]

# ---------------------------------------------------------------------------
# Layout  (800 × 600)
# ---------------------------------------------------------------------------
WIN_W, WIN_H = 800, 600

TRACK_STRIP_W   = 120      # left column width
TRACK_STRIP_H   = WIN_H    # full height
FX_PANEL_W      = 200      # right column width
WAVEFORM_X      = TRACK_STRIP_W
WAVEFORM_W      = WIN_W - TRACK_STRIP_W - FX_PANEL_W
WAVEFORM_H      = WIN_H - 80   # bottom bar height
BOTTOM_BAR_H    = 80
BOTTOM_BAR_Y    = WIN_H - BOTTOM_BAR_H

# ---------------------------------------------------------------------------
# Fonts — loaded lazily after pygame.init()
# ---------------------------------------------------------------------------
_fonts: dict = {}

def get_font(size: int, bold: bool = False) -> pygame.font.Font:
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = pygame.font.SysFont('monospace', size, bold=bold)
    return _fonts[key]

def init_fonts() -> None:
    """Call after pygame.init()."""
    for size in (10, 12, 14, 18, 22):
        get_font(size)
        get_font(size, bold=True)
