"""The PS1 preview viewport widget: camera controls, preview toggles, animation pose display."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from core.anim import posed_meshes
from .renderer import Camera, Renderer, build_buffers

log = logging.getLogger(__name__)

RESOLUTIONS = {"320x240": 240, "640x480": 480, "full": 0}


@dataclass
class PreviewOptions:
    resolution: str = "320x240"
    snap: bool = True
    affine: bool = True
    dither: bool = False
    wireframe: bool = False
    xray: bool = False
    show_atlas: bool = False
    nearest: bool = True
    turntable: bool = False


class Viewport(QOpenGLWidget):
    """Shows the converted scene. Controls: LMB orbit, MMB or Shift+LMB pan, wheel zoom,
    Ctrl+LMB or Q/E move up/down, F frame, T turntable."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(320, 240)
        self.opts = PreviewOptions()
        self.camera = Camera()
        self.renderer: Renderer | None = None
        self.scene = None
        self.rgba: np.ndarray | None = None
        self.alpha_cut = 0.5
        self.clip = None
        self.time = 0.0
        self._geo_dirty = self._tex_dirty = False
        self._last = QPoint()
        self._spin = QTimer(self)
        self._spin.timeout.connect(self._turn)
        self.gl_error = 0

    # ---------------------------------------------------------------- data
    def set_result(self, scene, rgba: np.ndarray, reframe: bool) -> None:
        self.scene, self.rgba = scene, rgba
        self._geo_dirty = self._tex_dirty = True
        if reframe:
            self.frame()
        self.update()

    def clear(self) -> None:
        self.scene, self.rgba = None, None
        self._geo_dirty = self._tex_dirty = True
        self.update()

    def set_pose(self, clip, t: float) -> None:
        self.clip, self.time = clip, t
        self._geo_dirty = True
        self.update()

    def set_options(self, **kw) -> None:
        tex = "nearest" in kw and kw["nearest"] != self.opts.nearest
        for k, v in kw.items():
            setattr(self.opts, k, v)
        if tex:
            self._tex_dirty = True
        if self.opts.turntable and not self._spin.isActive():
            self._spin.start(33)
        elif not self.opts.turntable:
            self._spin.stop()
        self.update()

    def frame(self) -> None:
        if self.scene is None or not self.scene.mesh_nodes():
            return
        pts = np.concatenate([p for p, _, _ in posed_meshes(self.scene, None, 0.0)])
        self.camera.frame(pts)
        self.update()

    # ---------------------------------------------------------------- GL
    def initializeGL(self) -> None:
        try:
            self.renderer = Renderer(self.context().functions())
        except RuntimeError as exc:
            log.error("viewport disabled: %s", exc)
            self.renderer = None

    def paintGL(self) -> None:
        f = self.context().functions()
        if self.renderer is None:
            f.glClearColor(0.1, 0.1, 0.1, 1)
            f.glClear(0x4000)
            return
        if self._geo_dirty:
            if self.scene is not None:
                tris, wire = build_buffers(posed_meshes(self.scene, self.clip, self.time), self.scene.meshes)
            else:
                tris, wire = np.zeros((0, 5), np.float32), np.zeros((0, 3), np.float32)
            self.renderer.set_geometry(tris, wire)
            self._geo_dirty = False
        if self._tex_dirty:
            data = None if self.rgba is None else np.clip(np.rint(self.rgba * 255), 0, 255).astype(np.uint8)
            self.renderer.set_texture(data, nearest=self.opts.nearest)
            self._tex_dirty = False
        dpr = self.devicePixelRatioF()
        w, h = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
        lh = RESOLUTIONS.get(self.opts.resolution, 240) or h
        low = (max(1, round(lh * w / h)), lh)
        o = self.opts
        self.renderer.render(self.defaultFramebufferObject(), w, h, self.camera.view_proj(w / h), low,
                             snap=o.snap, affine=o.affine, dither=o.dither, wireframe=o.wireframe, xray=o.xray,
                             show_atlas=o.show_atlas, alpha_cut=self.alpha_cut)
        self.gl_error = f.glGetError()
        if self.gl_error:
            log.warning("OpenGL error 0x%x", self.gl_error)

    # ---------------------------------------------------------------- input
    def _turn(self) -> None:
        self.camera.yaw += 1.0
        self.update()

    def mousePressEvent(self, e) -> None:
        self._last = e.position().toPoint()
        self.setFocus()

    def mouseMoveEvent(self, e) -> None:
        p = e.position().toPoint()
        dx, dy = p.x() - self._last.x(), p.y() - self._last.y()
        self._last = p
        b, mods = e.buttons(), e.modifiers()
        if b & Qt.MiddleButton or (b & Qt.LeftButton and mods & Qt.ShiftModifier):
            self.camera.pan(dx, dy, self.height())
        elif b & Qt.LeftButton and mods & Qt.ControlModifier:
            self.camera.lift(-dy * 0.01)
        elif b & Qt.LeftButton:
            self.camera.orbit(dx, dy)
        else:
            return
        self.update()

    def wheelEvent(self, e) -> None:
        self.camera.zoom(e.angleDelta().y() / 120.0)
        self.update()

    def keyPressEvent(self, e) -> None:
        k = e.key()
        if k == Qt.Key_F:
            self.frame()
        elif k == Qt.Key_Q:
            self.camera.lift(-0.05)
        elif k == Qt.Key_E:
            self.camera.lift(0.05)
        elif k == Qt.Key_T:
            self.set_options(turntable=not self.opts.turntable)
        else:
            super().keyPressEvent(e)
            return
        self.update()
