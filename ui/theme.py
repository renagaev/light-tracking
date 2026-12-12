"""Dark theme: colours and fonts shared by the window and the video overlay."""
from __future__ import annotations

import sys
import tkinter as tk
from dataclasses import dataclass
from tkinter import font as tkfont

BG = "#0F1115"  # window and video letterbox
SURFACE = "#171A21"  # cards, top bar
SURFACE_2 = "#20242D"  # segmented control track, hover
BORDER = "#2A2F3A"
TEXT = "#E8EAED"
TEXT_MUTED = "#8B93A1"
TEXT_DIM = "#5C6370"

GREEN = "#30D158"
AMBER = "#FFB020"
RED = "#FF453A"
BLUE = "#0A84FF"
PURPLE = "#BF5AF2"
CYAN = "#64D2FF"

# Overlay marks (also used for the legend).
TARGET = "#FFD60A"
AIM = "#FF2D95"
SCENE_CENTER = RED
TV = CYAN
PERSON = "#9AA0A6"


@dataclass(frozen=True, slots=True)
class Fonts:
    title: tkfont.Font
    body: tkfont.Font
    body_bold: tkfont.Font
    small: tkfont.Font
    caption: tkfont.Font
    status: tkfont.Font
    value: tkfont.Font
    overlay: tkfont.Font


def _mono_family() -> str:
    if sys.platform == "darwin":
        return "Menlo"
    if sys.platform.startswith("win"):
        return "Consolas"
    return "DejaVu Sans Mono"


def make_fonts(root: tk.Misc) -> Fonts:
    """Create fonts after the Tk root exists; uses the platform UI font family."""
    family = tkfont.nametofont("TkDefaultFont", root=root).actual("family")
    mono = _mono_family()
    return Fonts(
        title=tkfont.Font(root=root, family=family, size=15, weight="bold"),
        body=tkfont.Font(root=root, family=family, size=13),
        body_bold=tkfont.Font(root=root, family=family, size=13, weight="bold"),
        small=tkfont.Font(root=root, family=family, size=12),
        caption=tkfont.Font(root=root, family=family, size=10, weight="bold"),
        status=tkfont.Font(root=root, family=family, size=20, weight="bold"),
        value=tkfont.Font(root=root, family=mono, size=22, weight="bold"),
        overlay=tkfont.Font(root=root, family=family, size=10, weight="bold"),
    )
