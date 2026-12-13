"""Malformed-input fuzz harness for the five importers (glb, gltf, fbx, obj, blend).

Each source file gets 7 truncations + 60 random byte-flip mutations (seed 1) = 67 cases.
A case passes if load_model() returns or raises ValueError, in under 2 s and 500 MB.
Run from the repo root:  .venv/Scripts/python qa/fuzz.py
"""
import random
import shutil
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from core.io_fbx import write_fbx  # noqa: E402
from core.io_gltf import write_gltf  # noqa: E402
from core.io_obj import write_obj  # noqa: E402
from core.loader import load_model  # noqa: E402
from tests import meshes  # noqa: E402

out = Path(tempfile.mkdtemp(prefix="zfcrunch_fuzz_"))  # outside the repo: nothing to commit
s = meshes.car()
write_gltf(s, out / "a.glb"); write_gltf(s, out / "a.gltf"); write_fbx(s, out / "a.fbx"); write_obj(s, out / "a.obj")
files = [out / "a.glb", out / "a.gltf", out / "a.fbx", out / "a.obj"]

# test_assets/ is git-ignored, so the .blend source only exists on the author's machine
bl = next((REPO / "test_assets/blend/keypad_504").rglob("*.blend"), None)
if bl:
    files.append(bl)
else:
    print("SKIP .blend cases: test_assets/blend/keypad_504/*.blend not found")

rng = random.Random(1)
bad, total = [], 0
for f in files:
    data = f.read_bytes()
    cases = [data[:n] for n in (0, 8, 16, 40, len(data) // 3, len(data) // 2, len(data) - 1)]
    for _ in range(60):
        b = bytearray(data)
        for _ in range(rng.randint(1, 8)):
            b[rng.randrange(len(b))] = rng.randrange(256)
        cases.append(bytes(b))
    for i, c in enumerate(cases):
        p = out / f"case{f.suffix}"
        p.write_bytes(c)
        total += 1
        t = time.perf_counter()
        tracemalloc.start()
        try:
            load_model(p)
            kind = "ok"
        except ValueError:
            kind = "ValueError"
        except BaseException as e:
            kind = type(e).__name__
            bad.append((f.suffix, i, kind, str(e)[:100]))
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()
        dt = time.perf_counter() - t
        if dt > 2 or peak > 500:
            bad.append((f.suffix, i, f"slow/heavy {dt:.1f}s {peak:.0f}MB", kind))

print(f"cases {total} problems {len(bad)}")
for b in bad:
    print(b)
shutil.rmtree(out, ignore_errors=True)
sys.exit(1 if bad else 0)
