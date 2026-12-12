"""Convert many files with one set of settings (and so one palette): used by the CLI and Batch Convert."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .export import ExportOptions, export
from .loader import load_model
from .pipeline import convert
from .settings import Settings

log = logging.getLogger(__name__)


@dataclass
class BatchItem:
    source: Path
    output: Path | None = None
    ok: bool = False
    message: str = ""
    warnings: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def convert_one(path: Path, st: Settings, ex: ExportOptions, out_dir: Path) -> BatchItem:
    """Load, convert and export one file. Never raises: failures are reported in the item."""
    item = BatchItem(source=Path(path))
    try:
        scene = load_model(path)
        result = convert(scene, st)
        item.output = out_dir / (Path(path).stem + "." + ex.format)
        item.warnings = result.warnings + export(result.scene, item.output, ex, palette=result.palette)
        item.stats, item.ok = result.stats, True
    except Exception as exc:  # one bad file must not stop a batch
        log.debug("conversion of %s failed", path, exc_info=True)
        item.message = str(exc) or exc.__class__.__name__
    return item


def convert_many(paths: list[Path], st: Settings, ex: ExportOptions, out_dir: Path,
                 progress: Callable[[int, int, BatchItem], None] | None = None,
                 cancelled: Callable[[], bool] | None = None) -> list[BatchItem]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for i, p in enumerate(paths):
        if cancelled and cancelled():
            break
        item = convert_one(p, st, ex, out_dir)
        items.append(item)
        if progress:
            progress(i + 1, len(paths), item)
    return items
