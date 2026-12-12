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
  Textures/sub/sibling folders), procedural meshes (tests/meshes.py), 15 tests.

## Next
- M2: decimate → xatlas → bake albedo → quantise → dither → OBJ/GLB export, CLI, determinism test.

## Known issues
- FBX reader: curves evaluated linearly (tangents ignored; Blender/Maya "bake" exports match exactly),
  only the first animation layer, InheritType ignored, blend shapes ignored, ASCII-embedded textures ignored.
- FBX writer: Euler rotation keys between sparse quaternion keys interpolate slightly differently from
  slerp; use Resample FPS for exact stepped playback. Texture filtering cannot be stored in FBX (helpers set it).
- Preserve-original-UVs decimation locks UV seams as borders, so seam-heavy meshes stop above the target
  (pymeshlab's texture-aware collapse needs per-wedge texture ids its Python API cannot set).
- Error-diffusion dithers are a per-pixel Python loop: ~0.2 s at 256 px, seconds at 2048 px.
- FBX (io_fbx) and .blend (io_blend) modules arrive in M4/M5; loader/export already route to them.
