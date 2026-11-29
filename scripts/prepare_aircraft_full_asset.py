"""Decimate + weld the NASA X-57 mesh (Blender stage only; the frame is set later).

Two OBJs come out of one import, so both are in the *same* source frame and the
normaliser can apply one transform to both:

* ``<out-dir>/aircraft_full_orig_raw.obj``  - every triangle (1,369,522), reference
* ``<out-dir>/aircraft_full_dec_raw.obj``   - collapse-decimated to ``TARGET_TRIS``

Why the frame is not set here: Blender's OBJ exporter re-orients meshes (its default
``forward=-Z, up=Y`` moved the 1.70 m span onto another axis), so a frame decided here
would disagree with the frame the metrics use.  ``scripts/normalise_aircraft_asset.py``
owns rotation/scale/centring and applies the reference transform to both files.

Run::

    "C:\\Program Files\\Blender Foundation\\Blender 4.5\\blender.exe" --background \
        --factory-startup --python scripts/prepare_aircraft_full_asset.py
"""

from __future__ import annotations

import os
import pathlib

import bpy

ROOT = pathlib.Path(r"D:\isaac\embodied_ai")
SRC = ROOT / "assets" / "aircraft_full" / "source" / "X-57.glb"
OUT = pathlib.Path(r"D:\isaac\_scratch_assets")
TARGET_TRIS = int(os.environ.get("AIRCRAFT_TARGET_TRIS", "200000"))


def _only_mesh():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def _select(obj) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _weld(obj) -> None:
    _select(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.delete_loose(use_verts=True, use_edges=True, use_faces=False)
    bpy.ops.mesh.remove_doubles(threshold=1e-5)
    bpy.ops.object.mode_set(mode="OBJECT")
    print(f"welded: {len(obj.data.vertices)} verts / {len(obj.data.polygons)} faces")


def _decimate(obj, target_tris: int) -> None:
    have = len(obj.data.polygons)
    if have <= target_tris:
        return
    _select(obj)
    mod = obj.modifiers.new("dec", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = target_tris / have
    bpy.ops.object.modifier_apply(modifier=mod.name)
    print(f"decimated: {len(obj.data.polygons)} tris")


def _export(obj, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _select(obj)
    bpy.ops.wm.obj_export(filepath=str(path), export_selected_objects=True,
                          export_materials=False, export_normals=False,
                          export_uv=False, export_triangulated_mesh=True)
    print(f"wrote {path.name}: {len(obj.data.polygons)} tris, {path.stat().st_size // 1024} KB")


def _copy(obj, name: str):
    clone = obj.copy()
    clone.data = obj.data.copy()
    clone.name = name
    bpy.context.scene.collection.objects.link(clone)
    return clone


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SRC))
    base = _only_mesh()
    print(f"imported: {len(base.data.polygons)} tris")
    _weld(base)
    _export(base, OUT / "aircraft_full_orig_raw.obj")

    dec = _copy(base, "dec")
    _decimate(dec, TARGET_TRIS)
    _weld(dec)
    _export(dec, OUT / "aircraft_full_dec_raw.obj")


if __name__ == "__main__":
    main()
