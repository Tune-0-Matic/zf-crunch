"""Small matrix / quaternion helpers. Matrices are 4x4 numpy arrays used as M @ column_vector."""
from __future__ import annotations

import numpy as np


def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    """Quaternion (x, y, z, w) or (..., 4) array to rotation matrix (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def mat3_to_quat(m: np.ndarray) -> np.ndarray:
    """Rotation matrix (3, 3) to quaternion (x, y, z, w)."""
    m = np.asarray(m, dtype=np.float64)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def compose(t, r, s) -> np.ndarray:
    """Translation, quaternion (xyzw), scale -> 4x4 matrix."""
    m = np.eye(4)
    m[:3, :3] = quat_to_mat3(r) * np.asarray(s, dtype=np.float64)[None, :]
    m[:3, 3] = t
    return m


def decompose(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4x4 matrix -> (translation, quaternion xyzw, scale). Assumes no shear."""
    m = np.asarray(m, dtype=np.float64)
    t = m[:3, 3].copy()
    s = np.linalg.norm(m[:3, :3], axis=0)
    if np.linalg.det(m[:3, :3]) < 0:
        s[0] = -s[0]
    r = mat3_to_quat(m[:3, :3] / np.where(s == 0, 1, s)[None, :])
    return t, r, s


def transform_points(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Apply a 4x4 matrix to (N, 3) points."""
    return (p @ m[:3, :3].T + m[:3, 3]).astype(np.float32)


def transform_normals(m: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Apply the inverse-transpose of a 4x4 matrix to (N, 3) normals and renormalise."""
    nm = np.linalg.inv(m[:3, :3]).T
    out = n @ nm.T
    return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def face_normals(pos: np.ndarray, tris: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Per-face normals (area weighted when normalize=False)."""
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    n = np.cross(b - a, c - a)
    if normalize:
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    return n


def vertex_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals."""
    fn = face_normals(pos.astype(np.float64), tris, normalize=False)
    vn = np.zeros((len(pos), 3))
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)
    return vn.astype(np.float32)


def quat_slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Vectorised slerp between (N, 4) quaternions a and b with (N,) factors t."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64).copy()
    d = np.sum(a * b, axis=-1)
    b[d < 0] *= -1
    d = np.abs(d)
    t = np.asarray(t, np.float64)[..., None]
    lin = d > 0.9995
    th = np.arccos(np.clip(d, -1, 1))[..., None]
    sin = np.sin(th)
    sin = np.where(sin == 0, 1, sin)
    out = np.where(lin[..., None], a + t * (b - a),
                   (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / sin)
    return out / np.linalg.norm(out, axis=-1, keepdims=True)
