"""Optional engine helper files written next to an export."""
from __future__ import annotations

from pathlib import Path

UNITY_SCRIPT = """// ZF Crunch import helper. Put this file in any folder named "Editor" inside Assets/.
// Textures imported from a folder that contains a .zfcrunch marker get point filtering, no mipmaps
// and no compression, so the baked palette stays exact.
using System.IO;
using UnityEditor;
using UnityEngine;

public class ZFCrunchImporter : AssetPostprocessor
{
    static bool IsZFCrunchFolder(string assetPath)
    {
        string dir = Path.GetDirectoryName(assetPath);
        return dir != null && File.Exists(Path.Combine(dir, ".zfcrunch"));
    }

    void OnPreprocessTexture()
    {
        if (!IsZFCrunchFolder(assetPath)) return;
        var importer = (TextureImporter)assetImporter;
        importer.filterMode = FilterMode.Point;
        importer.mipmapEnabled = false;
        importer.textureCompression = TextureImporterCompression.Uncompressed;
        importer.alphaIsTransparency = true;
    }

    void OnPreprocessModel()
    {
        if (!IsZFCrunchFolder(assetPath)) return;
        var importer = (ModelImporter)assetImporter;
        importer.globalScale = 1f;
        importer.useFileScale = true;
        importer.materialImportMode = ModelImporterMaterialImportMode.ImportStandard;
    }
}
"""

GODOT_SCRIPT = """@tool
extends EditorScenePostImport
## ZF Crunch import helper for Godot 4. In the Import dock of a ZF Crunch .glb/.gltf/.fbx, set
## "Import Script" to this file and press Reimport: every material gets nearest filtering without
## mipmaps, and alpha-scissor for cut-out textures.

func _post_import(scene: Node) -> Object:
	_fix(scene)
	return scene

func _fix(node: Node) -> void:
	if node is MeshInstance3D and node.mesh:
		for i in node.mesh.get_surface_count():
			var mat := node.mesh.surface_get_material(i)
			if mat is BaseMaterial3D:
				mat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST
				if mat.transparency != BaseMaterial3D.TRANSPARENCY_DISABLED:
					mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
	for child in node.get_children():
		_fix(child)
"""


def write_helpers(out_dir: Path, opts) -> list[Path]:
    """Write the helper files the export options ask for. Returns the files written."""
    written = []
    if opts.unity_helper:
        (out_dir / "ZFCrunchImporter.cs").write_text(UNITY_SCRIPT, "utf-8")
        (out_dir / ".zfcrunch").write_text("Textures in this folder are imported with point filtering.\n", "utf-8")
        written += [out_dir / "ZFCrunchImporter.cs", out_dir / ".zfcrunch"]
    if opts.godot_helper:
        (out_dir / "zf_crunch_import.gd").write_text(GODOT_SCRIPT, "utf-8")
        written.append(out_dir / "zf_crunch_import.gd")
    return written
