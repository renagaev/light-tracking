"""User settings persisted between runs (per user, not in the project folder).

Location: macOS ``~/Library/Application Support/LightTracking/settings.json``,
Windows ``%APPDATA%\\LightTracking\\settings.json``, otherwise
``~/.config/light-tracking/settings.json``. ``LIGHT_TRACKING_SETTINGS`` overrides
the path (used by tests).
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

APP_NAME = "LightTracking"


@dataclass(slots=True)
class Settings:
    # Multiplier for beam speed/acceleration (core.beam_motion); 1.0 = default.
    beam_speed: float = 1.0


def settings_path() -> Path:
    override = os.environ.get("LIGHT_TRACKING_SETTINGS")
    if override:
        return Path(override)
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_NAME
    elif sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home())) / APP_NAME
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "light-tracking"
    return base / "settings.json"


def load_settings(path: Path | None = None) -> Settings:
    """Read settings; a missing or broken file gives defaults instead of an error."""
    path = path or settings_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Settings()
    if not isinstance(data, dict):
        return Settings()
    known = {f.name: f.type for f in fields(Settings)}
    values = {}
    for name, value in data.items():
        if name in known and isinstance(value, (int, float)) and not isinstance(value, bool):
            values[name] = float(value)
    return Settings(**values)


def save_settings(settings: Settings, path: Path | None = None) -> None:
    """Write atomically, so a crash mid-write never leaves a broken file. Errors are ignored."""
    path = path or settings_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass
