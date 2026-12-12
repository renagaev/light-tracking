"""Small custom widgets built from plain Tk labels/frames.

ttk and tk.Button ignore background colours on macOS (Aqua), so buttons are
labels with click/hover bindings to keep the theme on every platform.
"""
from __future__ import annotations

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
