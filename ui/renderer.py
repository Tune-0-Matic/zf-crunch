"""PS1-style OpenGL 3.3 renderer, independent of any widget so it can also draw offscreen (tests).

Draws the model into a low-resolution framebuffer (vertex snapping, affine texturing, 15-bit screen dither)
and scales it up with nearest-neighbour sampling."""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtGui import QImage, QMatrix4x4
from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat,
                              QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture, QOpenGLVertexArrayObject)

log = logging.getLogger(__name__)

GL_FLOAT, GL_TRIANGLES, GL_LINES = 0x1406, 0x0004, 0x0001
GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT = 0x4000, 0x0100
GL_DEPTH_TEST, GL_BLEND, GL_CULL_FACE = 0x0B71, 0x0BE2, 0x0B44
GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_LEQUAL = 0x0302, 0x0303, 0x0203
GL_FRAMEBUFFER = 0x8D40

MESH_VS = """#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec2 uv;
uniform mat4 mvp;
uniform vec2 res;
uniform int snap;
out vec2 uvPersp;
noperspective out vec2 uvAffine;
void main() {
    vec4 c = mvp * vec4(pos, 1.0);
    if (snap == 1 && c.w > 0.0) {
        vec2 half_res = res * 0.5;
        c.xy = floor(c.xy / c.w * half_res + 0.5) / half_res * c.w;
    }
    gl_Position = c;
    uvPersp = uv;
    uvAffine = uv;
}
"""

MESH_FS = """#version 330 core
in vec2 uvPersp;
noperspective in vec2 uvAffine;
uniform sampler2D tex;
uniform int affine;
uniform int dither;
uniform float alphaCut;
uniform float opacity;
uniform vec4 flatColor;
uniform int useFlat;
out vec4 frag;
const float bayer[16] = float[16](0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0,
                                  3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
void main() {
    vec4 t = useFlat == 1 ? flatColor : texture(tex, affine == 1 ? uvAffine : uvPersp);
    if (useFlat == 0 && t.a < alphaCut) discard;
    vec3 c = t.rgb;
    if (dither == 1) {
        int x = int(gl_FragCoord.x) & 3;
        int y = int(gl_FragCoord.y) & 3;
        c = floor(c * 31.0 + bayer[y * 4 + x] / 16.0) / 31.0;
    }
    frag = vec4(c, opacity);
}
"""

QUAD_VS = """#version 330 core
layout(location = 0) in vec2 pos;
uniform vec4 rect;
out vec2 uv;
void main() {
    uv = pos;
    gl_Position = vec4(rect.xy + pos * rect.zw, 0.0, 1.0);
}
"""

QUAD_FS = """#version 330 core
in vec2 uv;
uniform sampler2D tex;
uniform int flipY;
out vec4 frag;
void main() {
    vec4 c = texture(tex, vec2(uv.x, flipY == 1 ? 1.0 - uv.y : uv.y));
    frag = vec4(c.rgb, 1.0);
}
"""


def _program(vs: str, fs: str) -> QOpenGLShaderProgram:
    p = QOpenGLShaderProgram()
    if not p.addShaderFromSourceCode(QOpenGLShader.Vertex, vs) or \
            not p.addShaderFromSourceCode(QOpenGLShader.Fragment, fs) or not p.link():
        raise RuntimeError("shader build failed: " + p.log())
    return p


def perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])


def look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-9:
        s = np.cross(f, (0.0, 0.0, 1.0))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def qmat(m: np.ndarray) -> QMatrix4x4:
    return QMatrix4x4(*[float(v) for v in np.asarray(m, float).reshape(-1)])


class Renderer:
    """Owns GL resources; call every method with the context current."""

    def __init__(self, funcs):
        self.f = funcs
        self.mesh_prog = _program(MESH_VS, MESH_FS)
        self.quad_prog = _program(QUAD_VS, QUAD_FS)
        self.vao = QOpenGLVertexArrayObject()
        self.vao.create()
        self.vao.bind()
        self.tri_buf = self._buffer()
        self.wire_buf = self._buffer()
        self.quad_buf = self._buffer()
        quad = np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]], np.float32)
        self.quad_buf.bind()
        self.quad_buf.allocate(quad.tobytes(), quad.nbytes)
        self.tri_count = 0
        self.wire_count = 0
        self.texture: QOpenGLTexture | None = None
        self.atlas_size = (1, 1)
        self.fbo: QOpenGLFramebufferObject | None = None

    def _buffer(self) -> QOpenGLBuffer:
        b = QOpenGLBuffer(QOpenGLBuffer.VertexBuffer)
        b.create()
        b.setUsagePattern(QOpenGLBuffer.DynamicDraw)
        return b

    def set_geometry(self, tris: np.ndarray, wire: np.ndarray) -> None:
        """tris: (N, 5) float32 xyz+uv per triangle corner; wire: (M, 3) xyz line endpoints."""
        self.vao.bind()
        tris = np.ascontiguousarray(tris, np.float32)
        wire = np.ascontiguousarray(wire, np.float32)
        self.tri_buf.bind()
        self.tri_buf.allocate(tris.tobytes(), max(tris.nbytes, 4))
        self.wire_buf.bind()
        self.wire_buf.allocate(wire.tobytes(), max(wire.nbytes, 4))
        self.tri_count, self.wire_count = len(tris), len(wire)

    def set_texture(self, rgba: np.ndarray | None, nearest: bool = True) -> None:
        if self.texture is not None:
            self.texture.destroy()
            self.texture = None
        if rgba is None:
            return
        data = np.ascontiguousarray(rgba, np.uint8)
        h, w = data.shape[:2]
        img = QImage(data.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
        self.texture = QOpenGLTexture(img, QOpenGLTexture.DontGenerateMipMaps)
        flt = QOpenGLTexture.Nearest if nearest else QOpenGLTexture.Linear
        self.texture.setMinMagFilters(flt, flt)
        self.texture.setWrapMode(QOpenGLTexture.Repeat)
        self.atlas_size = (w, h)

    def _ensure_fbo(self, w: int, h: int) -> QOpenGLFramebufferObject:
        if self.fbo is None or self.fbo.width() != w or self.fbo.height() != h:
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setAttachment(QOpenGLFramebufferObject.Depth)
            self.fbo = QOpenGLFramebufferObject(w, h, fmt)
        return self.fbo

    def _bind_attr(self, prog, loc: int, size: int, stride: int, offset: int) -> None:
        prog.enableAttributeArray(loc)
        prog.setAttributeBuffer(loc, GL_FLOAT, offset, size, stride)

    def render(self, target_fbo: int, out_w: int, out_h: int, view_proj: np.ndarray, low_res: tuple[int, int],
               snap: bool = True, affine: bool = True, dither: bool = False, wireframe: bool = False,
               xray: bool = False, show_atlas: bool = False, alpha_cut: float = 0.5,
               background=(0.11, 0.11, 0.12)) -> None:
        f = self.f
        lw, lh = max(1, low_res[0]), max(1, low_res[1])
        fbo = self._ensure_fbo(lw, lh)
        fbo.bind()
        self.vao.bind()
        f.glViewport(0, 0, lw, lh)
        f.glClearColor(*background, 1.0)
        f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        f.glEnable(GL_DEPTH_TEST)
        f.glDepthFunc(GL_LEQUAL)
        p = self.mesh_prog
        p.bind()
        p.setUniformValue("mvp", qmat(view_proj))
        p.setUniformValue("res", float(lw), float(lh))
        p.setUniformValue1i("snap", int(snap))
        p.setUniformValue1i("affine", int(affine))
        p.setUniformValue1i("dither", int(dither))
        p.setUniformValue1f("alphaCut", float(alpha_cut))
        p.setUniformValue1i("tex", 0)
        if self.tri_count and self.texture is not None:
            self.texture.bind(0)
            self.tri_buf.bind()
            self._bind_attr(p, 0, 3, 20, 0)
            self._bind_attr(p, 1, 2, 20, 12)
            if xray:
                f.glEnable(GL_BLEND)
                f.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                f.glDepthMask(False)
            p.setUniformValue1i("useFlat", 0)
            p.setUniformValue1f("opacity", 0.45 if xray else 1.0)
            f.glDrawArrays(GL_TRIANGLES, 0, self.tri_count)
            f.glDepthMask(True)
            f.glDisable(GL_BLEND)
            p.disableAttributeArray(1)
        if wireframe and self.wire_count:
            self.wire_buf.bind()
            self._bind_attr(p, 0, 3, 12, 0)
            p.setUniformValue1i("useFlat", 1)
            p.setUniformValue1i("dither", 0)
            p.setUniformValue1f("opacity", 1.0)
            p.setUniformValue("flatColor", 1.0, 0.416, 0.0, 1.0)
            f.glDepthFunc(0x0207 if xray else GL_LEQUAL)  # GL_ALWAYS: x-ray shows hidden edges too
            f.glDrawArrays(GL_LINES, 0, self.wire_count)
        p.disableAttributeArray(0)
        fbo.release()
        # upscale with nearest filtering
        f.glBindFramebuffer(GL_FRAMEBUFFER, target_fbo)
        f.glViewport(0, 0, out_w, out_h)
        f.glDisable(GL_DEPTH_TEST)
        f.glClearColor(*background, 1.0)
        f.glClear(GL_COLOR_BUFFER_BIT)
        q = self.quad_prog
        q.bind()
        q.setUniformValue1i("tex", 0)
        f.glActiveTexture(0x84C0)
        f.glBindTexture(0x0DE1, fbo.texture())
        f.glTexParameteri(0x0DE1, 0x2800, 0x2600)  # MAG_FILTER = NEAREST
        f.glTexParameteri(0x0DE1, 0x2801, 0x2600)  # MIN_FILTER = NEAREST
        self.quad_buf.bind()
        self._bind_attr(q, 0, 2, 8, 0)
        q.setUniformValue("rect", -1.0, -1.0, 2.0, 2.0)
        q.setUniformValue1i("flipY", 0)
        f.glDrawArrays(GL_TRIANGLES, 0, 6)
        if show_atlas and self.texture is not None:
            aw, ah = self.atlas_size
            side = min(out_h * 0.28, out_w * 0.28)
            sw, sh = 2 * side * (aw / max(aw, ah)) / out_w, 2 * side * (ah / max(aw, ah)) / out_h
            self.texture.bind(0)
            q.setUniformValue("rect", 1.0 - sw - 16.0 / out_w, 1.0 - sh - 16.0 / out_h, sw, sh)
            q.setUniformValue1i("flipY", 1)
            f.glDrawArrays(GL_TRIANGLES, 0, 6)
        q.disableAttributeArray(0)


def build_buffers(posed: list, meshes: list) -> tuple[np.ndarray, np.ndarray]:
    """Flatten posed meshes to (N, 5) triangle corners (xyz, uv) and (M, 3) unique-edge line endpoints."""
    tris, wire = [], []
    for pos, _nrm, mi in posed:
        mesh = meshes[mi]
        uv = mesh.uvs[0] if mesh.uvs else np.zeros((len(pos), 2), np.float32)
        c = mesh.indices.reshape(-1)
        tris.append(np.concatenate([pos[c], uv[c]], 1))
        e = np.sort(np.concatenate([mesh.indices[:, [0, 1]], mesh.indices[:, [1, 2]], mesh.indices[:, [2, 0]]]), 1)
        e = np.unique(e, axis=0)
        wire.append(pos[e.reshape(-1)])
    if not tris:
        return np.zeros((0, 5), np.float32), np.zeros((0, 3), np.float32)
    return np.concatenate(tris).astype(np.float32), np.concatenate(wire).astype(np.float32)


def render_offscreen(scene, rgba: np.ndarray, size=(640, 480), **opts) -> tuple[QImage, int]:
    """Render a scene without a window (tests, thumbnails). Returns (image, GL error code)."""
    from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
    from core.anim import posed_meshes
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    if not ctx.create():
        raise RuntimeError("no OpenGL 3.3 context")
    surf = QOffscreenSurface()
    surf.setFormat(ctx.format())
    surf.create()
    if not ctx.makeCurrent(surf):
        raise RuntimeError("cannot make OpenGL context current")
    f = ctx.functions()
    f.glGetError()
    r = Renderer(f)
    tris, wire = build_buffers(posed_meshes(scene, None, 0.0), scene.meshes)
    r.set_geometry(tris, wire)
    r.set_texture(rgba)
    out_fmt = QOpenGLFramebufferObjectFormat()
    out = QOpenGLFramebufferObject(size[0], size[1], out_fmt)
    cam = Camera()
    cam.frame(tris[:, :3] if len(tris) else np.zeros((1, 3)))
    vp = cam.view_proj(size[0] / size[1])
    low = opts.pop("low_res", (320, 240))
    r.render(out.handle(), size[0], size[1], vp, low, **opts)
    err = f.glGetError()
    img = out.toImage()
    ctx.doneCurrent()
    return img, err


class Camera:
    """Orbit camera around a target point."""

    def __init__(self):
        self.yaw, self.pitch, self.distance = 35.0, 20.0, 4.0
        self.target = np.zeros(3)
        self.fov = 50.0
        self.radius = 1.0

    def eye(self) -> np.ndarray:
        y, p = np.radians(self.yaw), np.radians(self.pitch)
        return self.target + self.distance * np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])

    def view_proj(self, aspect: float) -> np.ndarray:
        near = max(self.distance * 0.01, 1e-3)
        far = self.distance + self.radius * 4 + 10
        return perspective(self.fov, aspect, near, far) @ look_at(self.eye(), self.target)

    def frame(self, points: np.ndarray) -> None:
        lo, hi = points.min(0), points.max(0)
        self.target = (lo + hi) / 2
        self.radius = max(float(np.linalg.norm(hi - lo)) / 2, 1e-3)
        self.distance = self.radius / np.sin(np.radians(self.fov) / 2) * 1.1

    def orbit(self, dx: float, dy: float) -> None:
        self.yaw -= dx * 0.4
        self.pitch = float(np.clip(self.pitch + dy * 0.4, -89, 89))

    def pan(self, dx: float, dy: float, view_h: int) -> None:
        scale = 2 * self.distance * np.tan(np.radians(self.fov) / 2) / max(view_h, 1)
        y, p = np.radians(self.yaw), np.radians(self.pitch)
        right = np.array([np.cos(y), 0, -np.sin(y)])
        fwd = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
        up = np.cross(fwd, right)
        self.target += (-dx * right + dy * up) * scale

    def zoom(self, steps: float) -> None:
        self.distance = float(np.clip(self.distance * (0.88 ** steps), 1e-3, 1e5))

    def lift(self, amount: float) -> None:
        self.target[1] += amount * self.radius
