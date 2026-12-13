"""FBX node tree: binary (7.x, 32- and 64-bit offsets) and ASCII parsing, binary 7.4 writing.

An FBX file is a tree of records: name, a list of typed properties, child records."""
from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
# Fixed timestamp / file id / footer id triple that FBX readers accept as consistent.
TIME_ID = "1970-01-01 10:00:00:000"
FILE_ID = b"\x28\xb3\x2a\xeb\xb6\x24\xcc\xc2\xbf\xc8\xb0\x2a\xa9\x2b\xfc\xf1"
FOOT_ID = b"\xfa\xbc\xab\x09\xd0\xc8\xd4\x66\xb1\x76\xfb\x83\x1c\xf7\x26\x7e"
FOOT_MAGIC = b"\xf8\x5a\x8c\x6a\xde\xf5\xd9\x7e\xec\xe9\x0c\xe3\x75\x8f\x29\x0b"

_ARRAY = {b"f": np.float32, b"d": np.float64, b"l": np.int64, b"i": np.int32, b"b": np.bool_}
_SCALAR = {b"Y": "<h", b"C": "<?", b"I": "<i", b"F": "<f", b"D": "<d", b"L": "<q"}


@dataclass
class FNode:
    name: str
    props: list = field(default_factory=list)
    children: list = field(default_factory=list)

    def find(self, name: str) -> "FNode | None":
        for c in self.children:
            if c.name == name:
                return c
        return None

    def find_all(self, name: str) -> list:
        return [c for c in self.children if c.name == name]

    def value(self, name: str, default=None):
        n = self.find(name)
        return n.props[0] if n is not None and n.props else default

    def add(self, name: str, *props, children=None) -> "FNode":
        n = FNode(name, list(props), children or [])
        self.children.append(n)
        return n


# ------------------------------------------------------------------------------------------- reading

def parse(data: bytes) -> FNode:
    """Parse a binary or ASCII FBX file into a root FNode. Raises ValueError on malformed input."""
    if data.startswith(MAGIC[:20]):
        return _parse_binary(data)
    head = data[:2048].decode("utf-8", "replace")
    if "FBXHeaderExtension" in head or head.lstrip().startswith(";"):
        return _parse_ascii(data.decode("utf-8", "replace"))
    raise ValueError("not an FBX file")


def _parse_binary(data: bytes) -> FNode:
    version = struct.unpack_from("<I", data, 23)[0]
    wide = version >= 7500
    root = FNode("", [version])
    pos = 27
    end = len(data)
    while pos < end:
        node, pos = _read_node(data, pos, wide)
        if node is None:
            break
        root.children.append(node)
    return root


def _read_node(data: bytes, pos: int, wide: bool):
    if wide:
        end_off, nprops, _plen = struct.unpack_from("<QQQ", data, pos)
        pos += 24
    else:
        end_off, nprops, _plen = struct.unpack_from("<III", data, pos)
        pos += 12
    name_len = data[pos]
    pos += 1
    if end_off == 0:
        return None, pos
    if end_off > len(data):
        raise ValueError("truncated FBX record")
    name = data[pos:pos + name_len].decode("ascii", "replace")
    pos += name_len
    node = FNode(name)
    for _ in range(nprops):
        val, pos = _read_prop(data, pos)
        node.props.append(val)
    sentinel = 25 if wide else 13
    while pos < end_off:
        if end_off - pos == sentinel and data[pos:end_off] == b"\x00" * sentinel:
            pos = end_off
            break
        child, pos = _read_node(data, pos, wide)
        if child is None:
            break
        node.children.append(child)
    return node, end_off


MAX_ARRAY_BYTES = 2 << 30


def _read_prop(data: bytes, pos: int):
    t = data[pos:pos + 1]
    pos += 1
    if t in _SCALAR:
        fmt = _SCALAR[t]
        return struct.unpack_from(fmt, data, pos)[0], pos + struct.calcsize(fmt)
    if t in _ARRAY:
        count, enc, clen = struct.unpack_from("<III", data, pos)
        pos += 12
        raw = data[pos:pos + clen]
        if enc == 1:  # inflate no more than the declared array size (guards against zlib bombs)
            want = count * np.dtype(_ARRAY[t]).itemsize
            if want > MAX_ARRAY_BYTES:
                raise ValueError(f"FBX array of {want} bytes exceeds the {MAX_ARRAY_BYTES >> 30} GiB limit")
            raw = zlib.decompressobj().decompress(raw, want)
        arr = np.frombuffer(raw, _ARRAY[t], count).copy()
        return arr, pos + clen
    if t in (b"S", b"R"):
        n = struct.unpack_from("<I", data, pos)[0]
        raw = data[pos + 4:pos + 4 + n]
        if t == b"S":
            s = raw.decode("utf-8", "replace")
            if "\x00\x01" in s:  # "Name\x00\x01Class" -> "Class::Name" like ASCII files
                a, b = s.split("\x00\x01", 1)
                s = f"{b}::{a}"
            return s, pos + 4 + n
        return raw, pos + 4 + n
    raise ValueError(f"unknown FBX property type {t!r}")


_TOKEN = re.compile(r'\s*(?:(;[^\n]*)|("(?:[^"\\]|\\.)*")|([A-Za-z_][\w|]*\s*:)|([{}])|(\*\d+)|(,)|'
                    r'([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)|([A-Za-z_][\w.]*))')


def _parse_ascii(text: str) -> FNode:
    """Minimal ASCII FBX parser: `Name: v, v, ... { children }`; `a: *N { a: ... }` arrays."""
    root = FNode("", [7400])
    stack = [root]
    cur: FNode | None = None
    pos = 0
    n = len(text)
    while pos < n:
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            pos += 1
            continue
        pos = m.end()
        comment, string, key, brace, count, comma, number, word = m.groups()
        if comment or comma or count:
            continue
        if key:
            name = key[:-1].strip()
            if name == "a" and cur is not None and stack[-1] is cur:
                continue  # array body marker: values follow
            cur = FNode(name)
            stack[-1].children.append(cur)
        elif brace == "{":
            if cur is not None:
                stack.append(cur)
        elif brace == "}":
            if len(stack) > 1:
                done = stack.pop()
                _ascii_arrays(done)
            cur = stack[-1] if len(stack) > 1 else None
        elif string is not None:
            if cur is not None:
                cur.props.append(string[1:-1])
        elif number is not None:
            if cur is not None:
                cur.props.append(float(number) if any(c in number for c in ".eE") else int(number))
        elif word is not None and cur is not None:
            cur.props.append(word)
    return root


def _ascii_arrays(node: FNode) -> None:
    """Turn the numeric prop list of array-style ASCII nodes into numpy arrays (like binary files)."""
    if node.name in ("Vertices", "Normals", "UV", "Colors", "Weights", "Transform", "TransformLink", "Matrix",
                     "KeyValueFloat", "Binormals", "Tangents", "NormalsW"):
        node.props = [np.array(node.props, np.float64)]
    elif node.name in ("PolygonVertexIndex", "UVIndex", "NormalsIndex", "ColorIndex", "Materials", "Indexes",
                       "Edges", "KeyAttrFlags", "KeyAttrRefCount"):
        node.props = [np.array(node.props, np.int64)]
    elif node.name == "KeyTime":
        node.props = [np.array(node.props, np.int64)]


# ------------------------------------------------------------------------------------------- writing

def _prop_bytes(v) -> bytes:
    if isinstance(v, bool):
        return b"C" + struct.pack("<?", v)
    if isinstance(v, int):
        if -(1 << 31) <= v < (1 << 31):
            return b"I" + struct.pack("<i", v)
        return b"L" + struct.pack("<q", v)
    if isinstance(v, float):
        return b"D" + struct.pack("<d", v)
    if isinstance(v, str):
        if "::" in v and not v.startswith("::"):  # "Class::Name" -> "Name\x00\x01Class"
            cls, name = v.split("::", 1)
            raw = name.encode("utf-8") + b"\x00\x01" + cls.encode("utf-8")
        else:
            raw = v.encode("utf-8")
        return b"S" + struct.pack("<I", len(raw)) + raw
    if isinstance(v, (bytes, bytearray)):
        return b"R" + struct.pack("<I", len(v)) + bytes(v)
    if isinstance(v, np.ndarray):
        code = {np.dtype(np.float32): b"f", np.dtype(np.float64): b"d", np.dtype(np.int64): b"l",
                np.dtype(np.int32): b"i", np.dtype(np.bool_): b"b"}[v.dtype]
        raw = np.ascontiguousarray(v).tobytes()
        if len(raw) > 128:
            comp = zlib.compress(raw, 6)
            return code + struct.pack("<III", len(v), 1, len(comp)) + comp
        return code + struct.pack("<III", len(v), 0, len(raw)) + raw
    if isinstance(v, Raw):
        return v.code + v.data
    raise TypeError(f"cannot encode FBX property {type(v)}")


class Raw:
    """A pre-encoded scalar with an explicit type code (e.g. 'Y' int16 or 'F' float32)."""

    def __init__(self, code: bytes, fmt: str, value):
        self.code, self.data = code, struct.pack(fmt, value)


def i16(v: int) -> Raw:
    return Raw(b"Y", "<h", v)


def f32(v: float) -> Raw:
    return Raw(b"F", "<f", v)


def i64(v: int) -> Raw:
    return Raw(b"L", "<q", v)


def _node_bytes(node: FNode, offset: int, is_last: bool = False) -> bytes:
    props = b"".join(_prop_bytes(p) for p in node.props)
    name = node.name.encode("ascii")
    head_len = 13 + len(name)
    body = bytearray()
    child_off = offset + head_len + len(props)
    for k, c in enumerate(node.children):
        body += _node_bytes(c, child_off + len(body), k == len(node.children) - 1)
    if node.children or (not node.props and not is_last):  # FBX SDK puts a null record after empty records
        body += b"\x00" * 13
    end = offset + head_len + len(props) + len(body)
    return struct.pack("<IIIB", end, len(node.props), len(props), len(name)) + name + props + bytes(body)


def write_binary(root: FNode, version: int = 7400) -> bytes:
    """Serialise top-level nodes as a binary FBX 7.4 file (32-bit offsets) with the standard footer."""
    out = bytearray(MAGIC + struct.pack("<I", version))
    for n in root.children:
        out += _node_bytes(n, len(out))
    out += b"\x00" * 13
    out += FOOT_ID + b"\x00" * 4
    pad = ((len(out) + 15) & ~15) - len(out)
    out += b"\x00" * (pad or 16)
    out += struct.pack("<I", version) + b"\x00" * 120 + FOOT_MAGIC
    return bytes(out)
