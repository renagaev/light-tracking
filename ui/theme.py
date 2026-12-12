"""Theme: a graphite ramp plus one warm tungsten accent.

The chrome stays neutral; the only warm colour is the beam (where the fixture
points) and the "fixture is controlled" state, like a lamp in a dark hall.
"""
from __future__ import annotations

import sys
import tkinter as tk
from dataclasses import dataclass
from tkinter import font as tkfont

# Graphite ramp.
BG = "#0E0F11"  # window, video letterbox
SURFACE = "#16181B"  # top bar, cards
SURFACE_2 = "#1E2024"  # control track, idle button
SURFACE_3 = "#2A2D32"  # selected segment, keycaps, hover
HAIRLINE = "#24262A"  # ~8% text on SURFACE

TEXT = "#ECEDEF"  # primary
TEXT_2 = "#A1A5AD"  # secondary
TEXT_3 = "#6B7078"  # muted

# The one accent: tungsten lamp light.
TUNGSTEN = "#F5B556"
ON_TUNGSTEN = "#1A1208"

# Semantic, toned down to sit in the palette.
OK = "#5BC77E"
ERROR = "#E5534B"

# Overlay marks.
TARGET = TEXT
PERSON = "#5E636B"
TV = "#7F93A8"
SCENE_CENTER = TEXT_2
AIM = TUNGSTEN


@dataclass(frozen=True, slots=True)
class Fonts:
    title: tkfont.Font
    body: tkfont.Font
    small: tkfont.Font
    caption: tkfont.Font
    status: tkfont.Font
    value: tkfont.Font
    mono_small: tkfont.Font
    overlay: tkfont.Font


def _mono_family() -> str:
    if sys.platform == "darwin":
        return "Menlo"
    if sys.platform.startswith("win"):
        return "Consolas"
    return "DejaVu Sans Mono"


def make_fonts(root: tk.Misc) -> Fonts:
    """Create fonts after the Tk root exists; platform UI family plus one mono for figures."""
    family = tkfont.nametofont("TkDefaultFont", root=root).actual("family")
    mono = _mono_family()
    return Fonts(
        title=tkfont.Font(root=root, family=family, size=16),
        body=tkfont.Font(root=root, family=family, size=13),
        small=tkfont.Font(root=root, family=family, size=12),
        caption=tkfont.Font(root=root, family=family, size=11),
        status=tkfont.Font(root=root, family=family, size=15),
        value=tkfont.Font(root=root, family=mono, size=20),
        mono_small=tkfont.Font(root=root, family=mono, size=12),
        overlay=tkfont.Font(root=root, family=family, size=11),
    )
