"""Small custom widgets built from plain Tk labels/frames.

ttk and tk.Button ignore background colours on macOS (Aqua), so buttons are
labels with click/hover bindings to keep the dark theme on every platform.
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
            fg: str = theme.TEXT_MUTED,
            active_bg: str = theme.BLUE,
            active_fg: str = "#FFFFFF",
            hover_bg: str = theme.BORDER,
            padx: int = 14,
            pady: int = 6,
    ) -> None:
        super().__init__(master, text=text, font=font, padx=padx, pady=pady, cursor="hand2")
        self._command = command
        self._colors = {"bg": bg, "fg": fg, "active_bg": active_bg, "active_fg": active_fg, "hover_bg": hover_bg}
        self._active = False
        self._enabled = True
        self._hover = False
        self.bind("<Button-1>", self._on_click)
        self.bind("<Enter>", lambda _event: self._set_hover(True))
        self.bind("<Leave>", lambda _event: self._set_hover(False))
        self._apply()

    def set_active(self, active: bool) -> None:
        if active != self._active:
            self._active = active
            self._apply()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        self.configure(cursor="hand2" if enabled else "arrow")
        self._apply()

    def set_colors(self, **colors: str) -> None:
        self._colors.update(colors)
        self._apply()

    def _on_click(self, _event) -> None:
        if self._enabled:
            self._command()

    def _set_hover(self, hover: bool) -> None:
        self._hover = hover
        self._apply()

    def _apply(self) -> None:
        colors = self._colors
        if not self._enabled:
            self.configure(bg=colors["bg"], fg=theme.TEXT_DIM)
        elif self._active:
            self.configure(bg=colors["active_bg"], fg=colors["active_fg"])
        else:
            self.configure(bg=colors["hover_bg"] if self._hover else colors["bg"], fg=colors["fg"])


class Card(tk.Frame):
    """Sidebar section with an uppercase caption."""

    def __init__(self, master: tk.Misc, title: str, *, fonts: theme.Fonts) -> None:
        super().__init__(master, bg=theme.SURFACE, highlightthickness=1, highlightbackground=theme.BORDER)
        tk.Label(self, text=title.upper(), font=fonts.caption, bg=theme.SURFACE, fg=theme.TEXT_DIM, anchor="w").pack(
            fill=tk.X, padx=14, pady=(12, 6)
        )
        self.body = tk.Frame(self, bg=theme.SURFACE)
        self.body.pack(fill=tk.X, padx=14, pady=(0, 12))


class InfoRow(tk.Frame):
    """``label ........ value`` row."""

    def __init__(self, master: tk.Misc, label: str, *, fonts: theme.Fonts) -> None:
        super().__init__(master, bg=theme.SURFACE)
        tk.Label(self, text=label, font=fonts.small, bg=theme.SURFACE, fg=theme.TEXT_MUTED).pack(side=tk.LEFT)
        self.value = tk.Label(self, text="—", font=fonts.small, bg=theme.SURFACE, fg=theme.TEXT)
        self.value.pack(side=tk.RIGHT)

    def set(self, text: str, color: str = theme.TEXT) -> None:
        set_label(self.value, text, color)


def set_label(label: tk.Label, text: str, color: str | None = None) -> None:
    """Update a label only when something changed (avoids relayout every tick)."""
    changes = {}
    if label.cget("text") != text:
        changes["text"] = text
    if color is not None and label.cget("fg") != color:
        changes["fg"] = color
    if changes:
        label.configure(**changes)
