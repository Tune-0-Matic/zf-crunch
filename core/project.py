"""ZF Crunch project files (.zfc): JSON with the source path, every setting, overrides and export options."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .export import ExportOptions, write_text_atomic
from .settings import Settings

VERSION = 1


@dataclass
class Project:
    source: str = ""
    settings: Settings = field(default_factory=Settings)
    export: ExportOptions = field(default_factory=ExportOptions)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        src = self.source
        try:  # store the model path relative to the project when possible, so folders can move
            src = str(Path(self.source).resolve().relative_to(path.resolve().parent))
        except ValueError:
            pass
        data = {"zfcrunch_project": VERSION, "source": src, "settings": self.settings.to_dict(),
                "export": self.export.to_dict()}
        write_text_atomic(path, json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        path = Path(path)
        try:
            data = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot read project {path.name}: {exc}") from exc
        if not isinstance(data, dict) or "zfcrunch_project" not in data:
            raise ValueError(f"{path.name} is not a ZF Crunch project")
        src = data.get("source", "")
        if src and not Path(src).is_absolute():
            src = str((path.parent / src).resolve())
        return cls(source=src, settings=Settings.from_dict(data.get("settings", {})),
                   export=ExportOptions.from_dict(data.get("export", {})))
