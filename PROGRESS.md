# ZF Crunch — progress

Resume here. Run tests: `.venv/Scripts/python -m pytest -q` (Windows) or `.venv/bin/python -m pytest -q`.
Setup: `py -3.12 -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt`

## Standing rules (from the user; keep across compacts)
1. Finish the step 2 trademark check, then make the repo private (`gh repo edit --visibility private`) and
   confirm. Status 2026-12-12: done; no product names or clone wording; GitHub reports PRIVATE.
2. Mark Blender/Godot comparison tests as slow and exclude them by default; report the new default suite
   time. Status: done (`addopts = -m "not slow"`); default suite 163 passed + 1 skipped in ~88 s.
3. Do NOT push any commits after a104dad until the user explicitly says so (a104dad is already on the PRIVATE remote from 2026-12-12; do not rewrite history).
4. Then continue with M10. No M11 benchmarks until the CPU is idle (check load first; ffmpeg must be gone).

## Milestone order (agreed with the user)
M1 → M2 → M3 (glTF) → M7 (UI, GLB first) → M8 (palettes/dither) → M9 (export, GLB/OBJ first) → M6 (bake extras)
→ M4 (FBX) → M5 (.blend) → M10 → M11 → M12. FBX and .blend get wired into the existing UI/export when they land.

## Agreed scope changes
- Python 3.12 (3.11 not installed; every library has a 3.12 wheel).
- Windows PyInstaller build locally; .github/workflows/build.yml for win/mac/linux marked "untested".
- Unity preset/script can only be verified by reading the FBX back (user does not use Unity).
- Cut: 50 palettes → ~12 hardware palettes; palette editor without ranges/ramps/HSV (undo/redo kept);
  "soften island edges" dropped; "bake piece into texture" deferred.
- M4: short ufbx 0.0.5 spike for skin/anim; if rigged FBX export runs long, ship static FBX first (known issue).

## Library decisions
- Decimation: pymeshlab only (quadric, `optimalplacement=False` keeps source vertices, so per-vertex
  vertex quality carries the source vertex id through the collapse → exact weight/colour transfer).
- Ray casting (AO, bake transfer, hidden faces): embreex (CPU, deterministic, no GL needed by CLI/tests).
- UV atlas: xatlas 0.0.11 (has add_uv_mesh for repacking existing UVs).
- PySide6-Essentials only (the full PySide6 meta package pulls WebEngine; uninstalling it broke QtWidgets
  until Essentials was force-reinstalled).

## Conventions
Scene model in core/scene.py: Y-up, metres, CCW, quats xyzw, colours float sRGB 0..1, UVs glTF-style (v down).
OBJ reader flips v. Matrices 4x4 used as M @ column vector.

## Done
- M1: scaffold, scene model, OBJ/MTL read+write, texture search (case/extension-insensitive, textures/
  Textures/sub/sibling folders, Textures/ 1-2 levels up), procedural meshes (tests/meshes.py).
- M2: pipeline gather → hidden faces → decimate (whole/pieces, per-piece budgets) → xatlas atlas (seeded,
  Pixel Size mode, chart variants) → bake (embree transfer, supersampling, dilation) → OKLab quantise
  (median cut / k-means, RGB555) → dither → weld → OBJ/GLB; CLI with exit codes; determinism across processes.
- M3: glTF/GLB read+write (sparse/strided accessors, data URIs, skins, animations, instancing, indexed PNG).
- M7: PySide6 UI: PS1 viewport (low-res FBO, vertex snap, affine, 15-bit dither, CPU skinning), properties
  tabs, pieces tree, texture view, animation bar, undo/redo (merged settings snapshots), drag-drop, prefs.
- M8: palette formats (GPL, JASC, RIFF, ACT, HEX, paint.net, image), 16 built-ins, palette editor with
  undo/redo, 17 dither patterns + docs/dither_patterns.png (tools/dither_grid.py), Batch Convert dialog +
  core/batch.py shared with the CLI (one palette across many assets).
- M9: export presets (Unity/Unreal/Godot/Blender/custom, user presets persisted in the config dir),
  Z-up/cm conversion, pivots, keep-separate/merge, key reduction, stepped resampling, Unity/Godot helpers.
  Godot 4.7.2 headless import test (skips without Godot).
- M6: bake extras: ray AO + map AO, relief from normal maps, metal darkening, emission, directional light,
  opacity masks, gutter dilation at 8/16 px, hidden-face removal (skipped for rigged/transparent).
- M4: FBX. ufbx spike: it parses, but its bindings segfault (iterating mesh.materials then touching
  scene.materials kills the interpreter), so it is not used. Own core/fbx_nodes.py (binary 7.x 32/64-bit
  records, ASCII parser, binary 7.4 writer) + core/io_fbx.py (axes/units, pivots, pre/post rotation,
  geometric transforms, normals, UV sets, colours, materials, external/embedded textures, skin clusters,
  animation stacks). Rigged FBX export shipped, not deferred. Verified: exact round trips, presets read
  back identical, Blender 5.4 import poses match to 1e-4 (tools/blender_fbx_check.py), ufbx parses our
  files, Godot 4.7.2 imports car.fbx (5 meshes) and limb.fbx (skeleton + anim). Unity unverified (by rule).

- M5: .blend reader without Blender: core/blend_file.py (classic 12-byte and 4.x/5.x 'BLENDER17-01' headers,
  20/24/32-byte BHeads, zstd/gzip, SDNA structs, pointer lookup scoped per datablock because Blender 5
  reuses data addresses across IDs) + core/io_blend.py (5.x AttributeStorage, 3.5-4.x CustomData, 2.8-3.4
  MVert/MPoly/MLoop; object transforms incl. rotation modes, deltas, parent inverse, saved obmat ≤3.x;
  view-layer visibility (excluded/hidden collections and objects skipped); material slots incl.
  object-linked; Principled/Diffuse/Emission graphs → colour, alpha, normal (+strength), metallic
  (+channel via Separate), emission, AO via name; packed + external images; Mirror modifier incl. mirror
  object and plane-face merge). Verified per object against Blender 5.4 (tools/blender_blend_check.py):
  triangles, world bounds and UVs match on 2.93 / 4.02 / 5.01 / 5.04 files and a generated fixture
  (tools/blender_blend_fixture.py, built at test time).
- Extra: pymeshlab calls serialised with a lock (preview + batch in parallel crashed the process);
  UI shows a non-blocking Geometry-tab warning when Preserve original UVs misses the triangle target.

- M10: .zfc projects (relative model path survives folder moves; app offers to locate a moved model),
  type-validated loading for projects/export options/preferences (bad values fall back to defaults with a
  log line instead of crashing later), preferences round trip + clamping + corrupt-file reset, UI scale
  75-200 % and bitmap/plain font applied live, excepthook logs + friendly dialog, Texture Import dialog,
  CLI `--project` without inputs (was unreachable: inputs were required). 16 tests.

- QA sweep (2026-12-12, qa/QA_SHEET.csv + qa/README.md, re-verified 2026-12-13): 19 fixed, QA-20
  (unsaved-changes prompt) deferred as a feature. Batch never overwrites sources ('_crunch' suffix in the source folder) or
  same-name inputs ('_2'); CLI range checks; atomic JSON saves; startup survives an unusable config folder;
  2 GiB decompression caps; RGB555 bit replication (white = 255) + raw 5-bit option; stale-export guard; batch
  Esc/Close cancel without freezing; ZFCRUNCH_BLENDER env var; pyproject deps. tests/test_qa_regressions.py.

## Measured numbers
- Atlas utilisation, Pixel Size mode, padding 1 (tpu 16 / 64): cube 1.000/1.000, car 0.967/0.966,
  sphere 0.830/0.781, torus 0.776/0.754.
- Suzanne 63k → 1k tris: 4.3 s (3.3 s decimation). c4 corvette 157k tris, 61 pieces → 1.5k @256 px: ~11 s.
- 5k-tri sphere @256 px: atlas 2.3 s, AO adds ~0.45 s (target < 1 s).
- M11 BEFORE (2026-12-12, idle CPU ~12 %, tools/benchmark.py, median of 3, load excluded):
  Suzanne 63k→1k @128/16c 4.12 s (decimate 3.16) · Corvette 157k→1.5k @256/16c 10.38 s (decimate 7.84,
  bake 1.39, atlas 0.82; load 1.77 s) · xatlas 5,096 tris @256 px 4.71 s. Targets: 1.5 s / 4 s / 1 s.
- Test suite: default 190 passed + 1 skipped in ~100 s; `pytest -m slow` (9 Blender/Godot comparisons) ~30 s.

## Next
- WAITING: user runs the GUI hands-on checklist and reports results. M11 starts only on "go" (check CPU idle + no ffmpeg first). Then M12 (build, CI, docs).
- User asks (2026-12-12), required before M11 closes:
  1. Mixamo 'With Skin' FBX in test_assets/mixamo/ → tests/test_m4_fbx.py::test_mixamo_* (skip until the
     file exists) compare our reader, our writer and Blender's import; fix curve/layer handling if they fail.
  2. Hard targets with before/after timings: Suzanne < 1.5 s, 157k Corvette < 4 s, xatlas on 5k tris < 1 s.
  3. Done: Preserve-UVs shortfall warning in the UI.

## Known issues
- FBX reader: curves evaluated linearly (tangents ignored; Blender/Maya "bake" exports match exactly),
  only the first animation layer, InheritType ignored, blend shapes ignored, ASCII-embedded textures ignored.
- FBX writer: Euler rotation keys between sparse quaternion keys interpolate slightly differently from
  slerp; use Resample FPS for exact stepped playback. Texture filtering cannot be stored in FBX (helpers set it).
- Preserve-original-UVs decimation locks UV seams as borders, so seam-heavy meshes stop above the target
  (pymeshlab's texture-aware collapse needs per-wedge texture ids its Python API cannot set).
- Error-diffusion dithers are a per-pixel Python loop: ~0.2 s at 256 px, seconds at 2048 px.
- .blend: static only (armatures, shape keys, modifiers other than Mirror ignored); 5.x object transforms
  are rebuilt from fields, so animated/constrained objects show their unanimated transform; n-gons are
  fan-triangulated (concave n-gons may fold); only the first scene / view layer decides visibility.
- Timing tests are sensitive to other CPU load (an external ffmpeg job pushed AO from 0.45 s to 1.1 s).
