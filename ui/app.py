"""GUI entry point: logging to a file, a crash-proof exception hook, theme, main window."""
from __future__ import annotations

import logging
import logging.handlers
import sys
import traceback

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from core.export import config_dir

log = logging.getLogger("zfcrunch")


def setup_logging() -> str:
    """Log to the config folder; if it cannot be created or written, log to the console instead."""
    try:
        path = str(config_dir() / "zfcrunch.log")
        handler = logging.handlers.RotatingFileHandler(path, maxBytes=2_000_000, backupCount=2, encoding="utf-8")
    except OSError as exc:
        path = f"the console (log file unavailable: {exc})"
        handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    return path


def install_excepthook(log_path: str) -> None:
    """Any uncaught exception on the UI thread is logged and shown; the app keeps running."""
    def hook(exc_type, exc, tb):
        detail = "".join(traceback.format_exception(exc_type, exc, tb))
        log.error("unhandled exception:\n%s", detail)
        try:
            from .dialogs import show_error
            show_error(QApplication.activeWindow(), "Something went wrong",
                       f"{exc_type.__name__}: {exc}\n\nZF Crunch is still running. Details were written to\n{log_path}",
                       detail)
        except Exception:  # never let the error dialog itself take the app down
            log.exception("error dialog failed")
    sys.excepthook = hook


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication(argv)
    app.setApplicationName("ZF Crunch")
    log_path = setup_logging()
    install_excepthook(log_path)
    from . import theme
    from .mainwindow import MainWindow
    from .prefs import Prefs
    prefs = Prefs.load()
    theme.apply(app, prefs.ui_scale, prefs.pixel_font)
    win = MainWindow(prefs)
    win.show()
    for arg in argv[1:]:
        if arg.lower().endswith(".zfc"):
            win.open_project(arg)
        elif not arg.startswith("-"):
            win.open_file(arg)
        break
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
