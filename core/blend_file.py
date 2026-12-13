"""Low-level .blend reading: header, file blocks (BHead), SDNA struct layouts, typed field access.

Supports the classic 12-byte header ('BLENDER-v304'/'BLENDER_v279': pointer size + endianness) with
20/24-byte BHeads, and the Blender 4.x/5.x header ('BLENDER17-01v0504') with 32-byte large BHeads.
Files may be gzip- or zstd-compressed."""
from __future__ import annotations

import bisect
import gzip
import re
import struct
from dataclasses import dataclass

import numpy as np

_PRIM = {"char": ("b", 1), "uchar": ("B", 1), "short": ("h", 2), "ushort": ("H", 2), "int": ("i", 4),
         "uint": ("I", 4), "float": ("f", 4), "double": ("d", 8), "int64_t": ("q", 8), "uint64_t": ("Q", 8),
         "int8_t": ("b", 1), "uint8_t": ("B", 1), "int16_t": ("h", 2), "uint16_t": ("H", 2),
         "int32_t": ("i", 4), "uint32_t": ("I", 4), "long": ("i", 4), "ulong": ("I", 4), "bool": ("?", 1)}


MAX_DECOMPRESSED = 2 << 30  # 2 GiB: refuse decompression bombs instead of exhausting memory


def _read_capped(stream) -> bytes:
    out = bytearray()
    while chunk := stream.read(1 << 24):
        out += chunk
        if len(out) > MAX_DECOMPRESSED:
            raise ValueError(f"file expands to more than {MAX_DECOMPRESSED >> 30} GiB; refusing to load it")
    return bytes(out)


def decompress(data: bytes) -> bytes:
    if data[:4] == b"\x28\xb5\x2f\xfd":
        import zstandard
        return _read_capped(zstandard.ZstdDecompressor().stream_reader(data))
    if data[:2] == b"\x1f\x8b":
        import io
        return _read_capped(gzip.GzipFile(fileobj=io.BytesIO(data)))
    return data


@dataclass
class Field:
    name: str  # bare name, e.g. "co" for "co[3]" or "next" for "*next"
    type: str
    offset: int
    size: int
    pointer: bool
    dims: tuple  # array dimensions, () for scalars


@dataclass
class Block:
    code: bytes
    sdna: int
    old: int
    size: int
    count: int
    offset: int  # byte offset of the data in the (decompressed) file
    scope: int = -1  # index of the ID block this data block belongs to


class BlendFile:
    """Parsed block table + SDNA. Pointers are resolved through each block's old address."""

    def __init__(self, data: bytes):
        data = decompress(data)
        if not data.startswith(b"BLENDER"):
            raise ValueError("not a .blend file")
        self.data = data
        if data[7:8] in (b"_", b"-"):  # classic header
            self.ptr = 8 if data[7:8] == b"-" else 4
            self.end = "<" if data[8:9] == b"v" else ">"
            self.version = int(data[9:12])
            pos, large = 12, False
        else:
            m = re.match(rb"BLENDER(\d\d)-(\d\d)([vV])(\d{4})", data[:17])
            if not m:
                raise ValueError("unknown .blend header")
            self.ptr, self.end, self.version = 8, "<" if m.group(3) == b"v" else ">", int(m.group(4))
            pos, large = int(m.group(1)), int(m.group(2)) >= 1
        self.blocks: list[Block] = []
        self.by_old: dict[int, Block] = {}
        self.ids: dict[int, Block] = {}  # ID blocks ('OB\0\0', 'ME\0\0', ...) by old address
        self.scoped: dict[tuple[int, int], Block] = {}  # (owning ID index, old address) -> data block
        scope = -1
        dna = None
        while pos + 8 <= len(data):
            if large:
                code, sdna, old, size, count = struct.unpack_from(self.end + "4siQqq", data, pos)
                pos += 32
            else:
                pfmt = "Q" if self.ptr == 8 else "I"
                code, size, old, sdna, count = struct.unpack_from(self.end + "4si" + pfmt + "ii", data, pos)
                pos += 16 + self.ptr
            if code == b"ENDB":
                break
            if code[2:] == b"\0\0":
                scope = len(self.blocks)
            b = Block(code, sdna, old, size, count, pos, scope)
            self.blocks.append(b)
            if old:
                self.by_old[old] = b
                if code[2:] == b"\0\0":
                    self.ids[old] = b
                self.scoped[(scope, old)] = b
            if code == b"DNA1":
                dna = b
            pos += size
        if dna is None:
            raise ValueError(".blend file has no DNA1 block")
        self._starts = [b.offset for b in self.blocks]
        self._parse_sdna(data[dna.offset:dna.offset + dna.size])

    # ------------------------------------------------------------------ SDNA
    def _parse_sdna(self, d: bytes) -> None:
        e = self.end
        pos = 8  # "SDNA" "NAME"
        n = struct.unpack_from(e + "i", d, pos)[0]
        pos += 4
        names = []
        for _ in range(n):
            z = d.index(b"\0", pos)
            names.append(d[pos:z].decode("ascii", "replace"))
            pos = z + 1
        pos = (pos + 3) & ~3
        pos += 4  # "TYPE"
        n = struct.unpack_from(e + "i", d, pos)[0]
        pos += 4
        types = []
        for _ in range(n):
            z = d.index(b"\0", pos)
            types.append(d[pos:z].decode("ascii", "replace"))
            pos = z + 1
        pos = (pos + 3) & ~3
        pos += 4  # "TLEN"
        tlen = list(struct.unpack_from(e + f"{n}h", d, pos))
        pos += 2 * n
        pos = (pos + 3) & ~3
        pos += 4  # "STRC"
        ns = struct.unpack_from(e + "i", d, pos)[0]
        pos += 4
        self.types, self.tlen = types, tlen
        self.structs: list[tuple[str, dict[str, Field]]] = []
        self.struct_index: dict[str, int] = {}
        for _ in range(ns):
            t, nf = struct.unpack_from(e + "hh", d, pos)
            pos += 4
            fields, off = {}, 0
            for _ in range(nf):
                ft, fn = struct.unpack_from(e + "hh", d, pos)
                pos += 4
                f = self._field(names[fn], types[ft], tlen[ft], off)
                fields[f.name] = f
                off += f.size
            self.struct_index[types[t]] = len(self.structs)
            self.structs.append((types[t], fields))

    def _field(self, raw: str, tname: str, tsize: int, off: int) -> Field:
        pointer = raw.startswith("*") or raw.startswith("(*")
        dims = tuple(int(x) for x in re.findall(r"\[(\d+)\]", raw))
        bare = re.sub(r"[\*\(\)]|\[\d+\]", "", raw).split("(")[0]
        if raw.startswith("(*"):  # function pointer "(*func)()"
            bare = raw[2:raw.index(")")]
        unit = self.ptr if pointer else tsize
        count = int(np.prod(dims)) if dims else 1
        return Field(bare, tname, off, unit * count, pointer, dims)

    # ------------------------------------------------------------------ access
    def fields(self, struct_name: str) -> dict[str, Field]:
        return self.structs[self.struct_index[struct_name]][1]

    def has(self, struct_name: str, field: str) -> bool:
        return struct_name in self.struct_index and field in self.fields(struct_name)

    def struct_of(self, b: Block) -> str:
        return self.structs[b.sdna][0]

    def find(self, code: bytes) -> list[Block]:
        return [b for b in self.blocks if b.code == code]

    def block(self, ptr: int, near: int | None = None) -> Block | None:
        """Resolve a pointer. Blender 5 reuses data addresses across datablocks (its reader keeps one
        pointer map per ID), so data pointers resolve inside the ID that owns `near` first."""
        if not ptr:
            return None
        if near is not None:
            i = bisect.bisect_right(self._starts, near) - 1
            if i >= 0:
                hit = self.scoped.get((self.blocks[i].scope, ptr))
                if hit is not None:
                    return hit
        return self.ids.get(ptr) or self.by_old.get(ptr)

    def deref(self, base: int, struct_name: str, field: str) -> Block | None:
        """The block a pointer field of the struct at `base` points to."""
        return self.block(self.get(base, struct_name, field, 0), near=base)

    def get(self, base: int, struct_name: str, field: str, default=None):
        """Read one field of the struct at absolute offset `base`."""
        f = self.fields(struct_name).get(field)
        if f is None:
            return default
        pos = base + f.offset
        if f.pointer:
            fmt = "Q" if self.ptr == 8 else "I"
            if f.dims:
                return list(struct.unpack_from(self.end + f"{int(np.prod(f.dims))}{fmt}", self.data, pos))
            return struct.unpack_from(self.end + fmt, self.data, pos)[0]
        if f.type == "char" and f.dims:
            raw = self.data[pos:pos + f.size]
            return raw.split(b"\0", 1)[0].decode("utf-8", "replace")
        if f.type in _PRIM:
            code, size = _PRIM[f.type]
            n = f.size // size
            vals = struct.unpack_from(self.end + f"{n}{code}", self.data, pos)
            if not f.dims:
                return vals[0]
            return np.array(vals).reshape(f.dims)
        return pos  # embedded struct: return its offset for nested access

    def array(self, ptr: int, dtype, width: int = 1, near: int | None = None) -> np.ndarray | None:
        """Raw data block behind a pointer as a numpy array of `width` columns."""
        b = self.block(ptr, near)
        if b is None:
            return None
        dt = np.dtype(dtype).newbyteorder(self.end)
        n = b.size // (dt.itemsize * width)
        arr = np.frombuffer(self.data, dt, n * width, b.offset).astype(np.dtype(dtype))
        return arr.reshape(n, width) if width > 1 else arr

    def listbase(self, base: int, struct_name: str, field: str) -> list[int]:
        """Offsets of the items of a ListBase field (each item's first member is `next`)."""
        lb = self.get(base, struct_name, field)
        out, ptr, seen, near = [], self.get(lb, "ListBase", "first"), set(), base
        while ptr and ptr not in seen:
            seen.add(ptr)
            b = self.block(ptr, near)
            if b is None:
                break
            out.append(b.offset)
            near = b.offset
            ptr = struct.unpack_from(self.end + ("Q" if self.ptr == 8 else "I"), self.data, b.offset)[0]
        return out

    def string(self, ptr: int, near: int | None = None) -> str:
        """A char* (separately allocated C string)."""
        b = self.block(ptr, near)
        if b is None:
            return ""
        return self.data[b.offset:b.offset + b.size].split(b"\0", 1)[0].decode("utf-8", "replace")

    def id_name(self, base: int) -> str:
        """Name of the ID struct at `base` without its 2-letter type prefix ('OBCube' -> 'Cube')."""
        return self.get(base, "ID", "name", "")[2:]

    def struct_array(self, b: Block) -> np.ndarray:
        """A block of SDNA structs as a numpy structured array (primitive fields only)."""
        name, fields = self.structs[b.sdna]
        size = self.tlen[self.types.index(name)]
        names, formats, offsets = [], [], []
        for f in fields.values():
            if f.pointer or f.type not in _PRIM or f.name.startswith("_pad"):
                continue
            code, unit = _PRIM[f.type]
            base = np.dtype(self.end + code) if unit > 1 else np.dtype(code)
            names.append(f.name)
            formats.append((base, f.dims) if f.dims else base)
            offsets.append(f.offset)
        dt = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": size})
        n = b.size // size
        return np.frombuffer(self.data, dt, n, b.offset)
