"""User preferences, stored as JSON in the per-user config folder."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields

from core.export import config_dir

log = logging.getLogger(__name__)


@dataclass
class Prefs:
    ui_scale: float = 1.0  # 0.75 .. 2.0
    pixel_font: bool = True  # False = plain sans-serif
    default_preset: str = "godot"
    recent_files: list = field(default_factory=list)
    preview_res: str = "320x240"
    last_dir: str = ""

    def add_recent(self, path: str, limit: int = 10) -> None:
        self.recent_files = [path] + [p for p in self.recent_files if p != path]
        del self.recent_files[limit:]

    def save(self) -> None:
        try:
            (config_dir() / "preferences.json").write_text(json.dumps(asdict(self), indent=2), "utf-8")
        except OSError as exc:
            log.warning("cannot save preferences: %s", exc)

    @classmethod
    def load(cls) -> "Prefs":
        p = config_dir() / "preferences.json"
        try:
            d = json.loads(p.read_text("utf-8")) if p.is_file() else {}
            names = {f.name for f in fields(cls)}
            prefs = cls(**{k: v for k, v in d.items() if k in names})
        except (OSError, ValueError, TypeError) as exc:
            log.warning("preferences reset (%s)", exc)
            prefs = cls()
        prefs.ui_scale = min(2.0, max(0.75, float(prefs.ui_scale)))
        return prefs
