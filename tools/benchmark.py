"""Pipeline timings for the M11 targets (median of N runs; file loading reported separately).

python tools/benchmark.py [--runs 3]
Cases skip when their file is missing from test_assets/. Run on an idle machine."""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.loader import load_model  # noqa: E402
from core.pipeline import build_low, convert, gather, reduce  # noqa: E402
from core.settings import Settings  # noqa: E402
from tests import meshes  # noqa: E402

CASES = [  # name, file (None = procedural), settings, target seconds
    ("suzanne 63k -> 1k", "test_assets/sample_suzanne.glb", Settings(target_tris=1000, tex_size=128, colors=16), 1.5),
    ("corvette 157k -> 1.5k", "test_assets/c4 corvette.glb", Settings(target_tris=1500, tex_size=256, colors=16), 4.0),
]


def _median(fn, runs: int) -> tuple[float, object]:
    times, out = [], None
    for _ in range(runs):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times), out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    ok = True
    for name, rel, st, target in CASES:
        path = ROOT / rel
        if not path.is_file():
            print(f"{name}: skipped ({rel} missing)")
            continue
        load_t, scene = _median(lambda: load_model(path), 1)
        total, result = _median(lambda: convert(scene, st), a.runs)
        stages = " ".join(f"{k} {v:.2f}" for k, v in result.stats["times"].items() if k != "total")
        verdict = "OK" if total < target else "OVER"
        ok &= total < target
        print(f"{name}: {total:.2f} s (target < {target:.1f} s) {verdict} | load {load_t:.2f} s | {stages}")
    sphere = meshes.uv_sphere(rings=50, segments=52)
    st = Settings(target_tris=6000, tex_size=256)
    sources = gather(sphere, st)
    reduced = reduce(sources, st)
    atlas_t, _ = _median(lambda: build_low(sources, reduced, st), a.runs)
    ok &= atlas_t < 1.0
    print(f"xatlas {sphere.triangle_count} tris @256 px: {atlas_t:.2f} s (target < 1.0 s) {'OK' if atlas_t < 1.0 else 'OVER'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
