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


def output_stem(path: Path, out_dir: Path, used: set[str]) -> str:
    """Output file stem for `path`: '_crunch' added when writing into the source's own folder (so the
    source model and its stem-named textures are never overwritten), '_2', '_3'... for names already
    used in this batch (case-insensitive, as on Windows)."""
    stem = Path(path).stem
    if Path(path).resolve().parent == Path(out_dir).resolve():
        stem += "_crunch"
    base, n = stem, 1
    while stem.lower() in used:
        n += 1
        stem = f"{base}_{n}"
    used.add(stem.lower())
    return stem


def convert_one(path: Path, st: Settings, ex: ExportOptions, out_dir: Path, stem: str | None = None) -> BatchItem:
    """Load, convert and export one file. Never raises: failures are reported in the item."""
    item = BatchItem(source=Path(path))
    try:
        scene = load_model(path)
        result = convert(scene, st)
        item.output = out_dir / ((stem or output_stem(path, out_dir, set())) + "." + ex.format)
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
    items, used = [], set()
    for i, p in enumerate(paths):
        if cancelled and cancelled():
            break
        item = convert_one(p, st, ex, out_dir, output_stem(p, out_dir, used))
        items.append(item)
        if progress:
            progress(i + 1, len(paths), item)
    return items
