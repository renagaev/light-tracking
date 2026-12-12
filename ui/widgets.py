"""Small custom widgets built from plain Tk labels/frames.

ttk and tk.Button ignore background colours on macOS (Aqua), so buttons are
labels with click/hover bindings to keep the theme on every platform.
"""
from __future__ import annotations

import math
import tkinter as tk
from typing import Callable

from ui import theme


class PillButton(tk.Label):
    def __init__(
            self,
            master: tk.Misc,
            text: str,
            command: Callable[[], None],
            *,
            font,
            bg: str = theme.SURFACE_2,
            fg: str = theme.TEXT_2,
            active_bg: str = theme.SURFACE_3,
            active_fg: str = theme.TEXT,
            hover_bg: str = theme.SURFACE_3,
            padx: int = 12,
            pady: int = 6,
    ) -> None:
        super().__init__(master, text=text, font=font, padx=padx, pady=pady, cursor="hand2")
        self._command = command
        self._colors = {"bg": bg, "fg": fg, "active_bg": active_bg, "active_fg": active_fg, "hover_bg": hover_bg}
        self._active = False
        self._hover = False
        self.bind("<Button-1>", lambda _event: self._command())
        self.bind("<Enter>", lambda _event: self._set_hover(True))
        self.bind("<Leave>", lambda _event: self._set_hover(False))
        self._apply()

    def set_active(self, active: bool) -> None:
        if active != self._active:
            self._active = active
            self._apply()

    def _set_hover(self, hover: bool) -> None:
        self._hover = hover
        self._apply()

    def _apply(self) -> None:
        colors = self._colors
        if self._active:
            self.configure(bg=colors["active_bg"], fg=colors["active_fg"])
        else:
            self.configure(bg=colors["hover_bg"] if self._hover else colors["bg"], fg=colors["fg"])


class Card(tk.Frame):
    """Sidebar section with a quiet sentence-case caption."""

    def __init__(self, master: tk.Misc, title: str, *, fonts: theme.Fonts) -> None:
        super().__init__(master, bg=theme.SURFACE, highlightthickness=1, highlightbackground=theme.HAIRLINE)
        tk.Label(self, text=title, font=fonts.caption, bg=theme.SURFACE, fg=theme.TEXT_3, anchor="w").pack(
            fill=tk.X, padx=12, pady=(8, 4)
        )
        self.body = tk.Frame(self, bg=theme.SURFACE)
        self.body.pack(fill=tk.X, padx=12, pady=(0, 12))


class InfoRow(tk.Frame):
    """``label ........ value`` row; values are mono so digits line up."""

    def __init__(self, master: tk.Misc, label: str, *, fonts: theme.Fonts) -> None:
        super().__init__(master, bg=theme.SURFACE)
        tk.Label(self, text=label, font=fonts.small, bg=theme.SURFACE, fg=theme.TEXT_2).pack(side=tk.LEFT)
        self.value = tk.Label(self, text="—", font=fonts.mono_small, bg=theme.SURFACE, fg=theme.TEXT)
        self.value.pack(side=tk.RIGHT)

    def set(self, text: str, color: str = theme.TEXT) -> None:
        set_label(self.value, text, color)


class StatusDot(tk.Canvas):
    """8px round status indicator (a glyph would scale with the font and look heavy)."""

    def __init__(self, master: tk.Misc, *, bg: str) -> None:
        super().__init__(master, width=8, height=8, bg=bg, highlightthickness=0)
        self._dot = self.create_oval(0, 0, 8, 8, fill=theme.TEXT_3, outline="")
        self._color = theme.TEXT_3

    def set(self, color: str) -> None:
        if color != self._color:
            self._color = color
            self.itemconfigure(self._dot, fill=color)


class Slider(tk.Canvas):
    """Themed horizontal slider on a log scale (native ttk.Scale ignores colours on macOS).

    ``on_change`` fires while dragging, ``on_release`` once when the drag ends.
    """

    HEIGHT = 20
    KNOB_RADIUS = 7

    def __init__(
            self,
            master: tk.Misc,
            *,
            width: int,
            minimum: float,
            maximum: float,
            value: float,
            on_change: Callable[[float], None],
            on_release: Callable[[float], None],
            bg: str,
    ) -> None:
        super().__init__(master, width=width, height=self.HEIGHT, bg=bg, highlightthickness=0, cursor="hand2")
        self._width = width
        self._min, self._max = minimum, maximum
        self._on_change, self._on_release = on_change, on_release
        self._value = self._clamp(value)
        cy = self.HEIGHT / 2
        left, right = self.KNOB_RADIUS, width - self.KNOB_RADIUS
        self.create_line(left, cy, right, cy, fill=theme.SURFACE_3, width=4, capstyle=tk.ROUND)
        self._fill = self.create_line(left, cy, left, cy, fill=theme.TEXT_2, width=4, capstyle=tk.ROUND)
        r = self.KNOB_RADIUS
        self._knob = self.create_oval(0, cy - r, 2 * r, cy + r, fill=theme.TEXT, outline=theme.SURFACE, width=2)
        self.bind("<ButtonPress-1>", self._drag)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)
        self._redraw()

    @property
    def value(self) -> float:
        return self._value

    def _clamp(self, value: float) -> float:
        return min(max(value, self._min), self._max)

    def _to_position(self, value: float) -> float:
        span = math.log(self._max / self._min)
        return math.log(value / self._min) / span

    def _from_position(self, position: float) -> float:
        position = min(max(position, 0.0), 1.0)
        return self._min * (self._max / self._min) ** position

    def _track_x(self, position: float) -> float:
        return self.KNOB_RADIUS + position * (self._width - 2 * self.KNOB_RADIUS)

    def _drag(self, event) -> None:
        position = (event.x - self.KNOB_RADIUS) / max(self._width - 2 * self.KNOB_RADIUS, 1)
        value = round(self._from_position(position), 2)
        if value != self._value:
            self._value = value
            self._redraw()
            self._on_change(value)

    def _release(self, event) -> None:
        self._drag(event)
        self._on_release(self._value)

    def _redraw(self) -> None:
        x = self._track_x(self._to_position(self._value))
        cy = self.HEIGHT / 2
        r = self.KNOB_RADIUS
        self.coords(self._fill, self.KNOB_RADIUS, cy, x, cy)
        self.coords(self._knob, x - r, cy - r, x + r, cy + r)


def keycap(master: tk.Misc, text: str, *, fonts: theme.Fonts) -> tk.Label:
    return tk.Label(master, text=text, font=fonts.caption, bg=theme.SURFACE_3, fg=theme.TEXT_2, padx=6, pady=1)


def set_label(label: tk.Label, text: str, color: str | None = None) -> None:
    """Update a label only when something changed (avoids relayout every tick)."""
    changes = {}
    if label.cget("text") != text:
        changes["text"] = text
    if color is not None and label.cget("fg") != color:
        changes["fg"] = color
    if changes:
        label.configure(**changes)
