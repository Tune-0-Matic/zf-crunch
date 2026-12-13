# ZF Crunch

Desktop app and command-line tool that turns any 3D model into a PS1-style game asset: fewer triangles,
one small texture atlas, a limited palette, optional dithering, and export presets for game engines.

Reads `.fbx`, `.glb` / `.gltf`, `.obj` (+ `.mtl`) and `.blend` (Blender 2.80 – 5.x, no Blender install
needed). Writes FBX, GLB, glTF and OBJ.

## Setup (Windows)

Requires Python 3.12.

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-dev.txt
```

## Run

App:

```
.venv\Scripts\python -m ui [model or .zfc project]
```

Command line (one or more files or glob patterns):

```
.venv\Scripts\python -m cli models\*.glb --tris 800 --tex 128 --colors 16 --preset godot --out out
```

`--project scene.zfc` re-runs a project saved from the app (its model, settings and export options);
flags given alongside it override the project. `python -m cli --help` lists every option.
Exit code 0 means every file converted; 1 means at least one failed; 2 means bad arguments.

## Tests

```
.venv\Scripts\python -m pytest            # default suite
.venv\Scripts\python -m pytest -m slow    # comparisons against real Blender / Godot installs
```

The slow tests start Blender 5.x and Godot 4.x as subprocesses and compare their imports with ZF Crunch's
own readers and writers; they skip when those programs are not found. Set `ZFCRUNCH_BLENDER` and
`ZFCRUNCH_GODOT` to the executables, or put `blender` / `godot` on PATH. Tests that read files from
`test_assets/` skip when the files are not present.
