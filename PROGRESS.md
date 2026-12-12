# ZF Crunch — progress

Resume here. Run tests: `.venv/Scripts/python -m pytest -q` (Windows) or `.venv/bin/python -m pytest -q`.
Setup: `py -3.12 -m venv .venv && .venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt`

## Milestone order (agreed with the user)
M1 → M2 → M3 (glTF) → M7 (UI, GLB first) → M8 (palettes/dither) → M9 (export, GLB/OBJ first) → M6 (bake extras)
→ M4 (FBX) → M5 (.blend) → M10 → M11 → M12. FBX and .blend get wired into the existing UI/export when they land.

## Agreed scope changes
- Python 3.12 (3.11 not installed; every library has a 3.12 wheel).
- Windows PyInstaller build locally; .github/workflows/build.yml for win/mac/linux marked "untested". Never push.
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

## Measured numbers
- Atlas utilisation, Pixel Size mode, padding 1 (tpu 16 / 64): cube 1.000/1.000, car 0.967/0.966,
  sphere 0.830/0.781, torus 0.776/0.754.
- Suzanne 63k → 1k tris: 4.3 s (3.3 s decimation). c4 corvette 157k tris, 61 pieces → 1.5k @256 px: ~11 s.
- 5k-tri sphere @256 px: atlas 2.3 s, AO adds ~0.45 s (target < 1 s).
- Test suite: 140 passed (~77 s).

## Next
- M5: .blend reader (SDNA, zstd/gzip, packed/external images, Principled BSDF maps, Mirror modifier).
- Then M10 (projects/prefs tests), M11 (performance: decimation + atlas time), M12 (build, CI, docs).

## Known issues
- FBX reader: curves evaluated linearly (tangents ignored; Blender/Maya "bake" exports match exactly),
  only the first animation layer, InheritType ignored, blend shapes ignored, ASCII-embedded textures ignored.
- FBX writer: Euler rotation keys between sparse quaternion keys interpolate slightly differently from
  slerp; use Resample FPS for exact stepped playback. Texture filtering cannot be stored in FBX (helpers set it).
- Preserve-original-UVs decimation locks UV seams as borders, so seam-heavy meshes stop above the target
  (pymeshlab's texture-aware collapse needs per-wedge texture ids its Python API cannot set).
- Error-diffusion dithers are a per-pixel Python loop: ~0.2 s at 256 px, seconds at 2048 px.
- .blend (io_blend) arrives in M5; loader already routes to it.
