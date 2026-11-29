"""Build the M1-B0 Blender assembly project and preview renders.

Run with:
    blender.exe --background --factory-startup --python scripts/build_aircraft_blend.py
"""

from __future__ import annotations

import json
import math
import pathlib

import bpy
from mathutils import Matrix, Vector

ROOT = pathlib.Path(r"D:\isaac\embodied_ai")
SOURCE = ROOT / "assets" / "aircraft_fuselage" / "source" / "eclipson_model_z"
PROCESSED = ROOT / "assets" / "aircraft_fuselage" / "processed"
BLEND_DIR = ROOT / "assets" / "aircraft_fuselage" / "blender"
TRANSFORMS = PROCESSED / "assembly_transforms.json"

ACTIVE = ("Fus1", "Fus2", "Fus3", "Fus4", "Fus5")
ALTERNATIVE = ("Fus1_intake",)
COLORS = {
    "Fus1": (0.72, 0.16, 0.14, 1.0),
    "Fus1_intake": (0.90, 0.55, 0.20, 1.0),
    "Fus2": (0.20, 0.48, 0.72, 1.0),
    "Fus3": (0.22, 0.58, 0.34, 1.0),
    "Fus4": (0.52, 0.34, 0.66, 1.0),
    "Fus5": (0.16, 0.62, 0.66, 1.0),
}


def material(name: str, rgba: tuple[float, float, float, float]):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = rgba
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.55
        bsdf.inputs["Metallic"].default_value = 0.0
    return mat


def import_part(name: str, transform: list[list[float]]):
    path = SOURCE / f"{name}.stl"
    if not path.exists():
        raise FileNotFoundError(path)
    bpy.ops.wm.stl_import(
        filepath=str(path),
        global_scale=1.0,
        use_scene_unit=False,
        forward_axis="Y",
        up_axis="Z",
        use_mesh_validate=True,
    )
    selected = list(bpy.context.selected_objects)
    if len(selected) != 1:
        raise RuntimeError(f"expected one imported object for {name}, got {selected}")
    obj = selected[0]
    obj.name = name
    obj.data.name = f"{name}_mesh"
    obj.matrix_world = Matrix(transform)
    obj["source_file"] = path.name
    obj["units_raw"] = "mm"
    obj["units_assigned"] = "m after assembly transform"
    obj.data.materials.append(material(f"{name}_mat", COLORS[name]))
    obj.color = COLORS[name]
    # Make the assembly readable in solid mode too.
    for poly in obj.data.polygons:
        poly.use_smooth = False
    return obj


def bbox_world(objects):
    points = []
    for obj in objects:
        points.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
    lo = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    hi = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    return lo, hi


def look_at(obj, location, target, up="Y"):
    obj.location = Vector(location)
    direction = Vector(target) - Vector(location)
    obj.rotation_euler = direction.to_track_quat("-Z", up).to_euler()


def setup_preview_scene(lo: Vector, hi: Vector):
    scene = bpy.context.scene
    # Workbench gives a crisp, color-coded diagnostic preview without blowing
    # out the low-roughness painted surfaces under area lights.
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 700
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.fps = 24
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "OBJECT"
    shading.show_shadows = True
    shading.show_cavity = True
    shading.cavity_type = "BOTH"
    shading.background_type = "VIEWPORT"
    shading.background_color = (0.035, 0.045, 0.055)
    shading.show_object_outline = False
    scene.display.render_aa = "8"

    # Floor, kept out of the active aircraft collection and out of OBJ export.
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, lo.z - 0.002))
    floor = bpy.context.object
    floor.name = "PreviewFloor"
    floor.color = (0.08, 0.09, 0.10, 1.0)
    floor.data.materials.append(material("PreviewFloorMat", (0.10, 0.12, 0.14, 1.0)))
    for coll in list(floor.users_collection):
        coll.objects.unlink(floor)
    bpy.data.collections["Preview"].objects.link(floor)

    for name, loc, energy, size in (
        ("Key", (0.9, -1.2, 1.4), 900.0, 1.2),
        ("Fill", (-1.0, -0.4, 0.8), 500.0, 1.0),
        ("Rim", (0.2, 1.2, 1.0), 700.0, 0.8),
    ):
        data = bpy.data.lights.new(name, "AREA")
        data.energy = energy
        data.shape = "DISK"
        data.size = size
        light = bpy.data.objects.new(name, data)
        light.location = loc
        look_at(light, loc, (0.0, 0.0, 0.0))
        bpy.context.scene.collection.objects.link(light)

    cam_data = bpy.data.cameras.new("PreviewCamera")
    cam = bpy.data.objects.new("PreviewCamera", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def render_view(cam, path, location, target, ortho=None, lens=55.0, up="Y"):
    scene = bpy.context.scene
    cam.data.type = "ORTHO" if ortho is not None else "PERSP"
    if ortho is not None:
        cam.data.ortho_scale = ortho
    else:
        cam.data.lens = lens
        cam.data.sensor_width = 36.0
    look_at(cam, location, target, up=up)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    print("RENDER", path)


def main():
    data = json.loads(TRANSFORMS.read_text(encoding="utf-8"))
    if not data.get("parts"):
        raise RuntimeError("assembly_transforms.json missing parts")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "METERS"

    aircraft = bpy.data.collections.new("AircraftFuselage")
    alternatives = bpy.data.collections.new("Alternatives")
    alternatives.hide_viewport = True
    alternatives.hide_render = True
    preview = bpy.data.collections.new("Preview")
    scene.collection.children.link(aircraft)
    scene.collection.children.link(alternatives)
    scene.collection.children.link(preview)

    root = bpy.data.objects.new("AircraftFuselage", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.15
    aircraft.objects.link(root)
    root["source"] = "Pinshape item 45402 / Eclipson Model Z"
    root["license"] = "CC BY 4.0"
    root["units"] = "meters; aircraft_local +X nose, +Y lateral, +Z up"
    root["assembly_note"] = "geometry-derived candidate; see processed/ASSEMBLY_REPORT.md"
    root["active_parts"] = ", ".join(ACTIVE)
    root["alternative_parts"] = ", ".join(ALTERNATIVE)

    active_objects = []
    all_objects = []
    for name in ACTIVE + ALTERNATIVE:
        entry = data["parts"].get(name)
        if entry is None:
            raise KeyError(f"missing transform for {name}")
        obj = import_part(name, entry["local_transform_4x4"])
        all_objects.append(obj)
        if name in ACTIVE:
            aircraft.objects.link(obj)
            obj.parent = root
            active_objects.append(obj)
        else:
            alternatives.objects.link(obj)
        # Remove the default imported collection link.
        for coll in list(obj.users_collection):
            if coll not in (aircraft, alternatives):
                coll.objects.unlink(obj)

    lo, hi = bbox_world(active_objects)
    size = hi - lo
    print("ASSEMBLY_BBOX_M", [round(v, 9) for v in lo], [round(v, 9) for v in hi])
    print("ASSEMBLY_EXTENT_M", [round(v, 9) for v in size])
    expected = json.loads((PROCESSED / "ground_truth_metadata.json").read_text(encoding="utf-8"))["geometry"]["extent_m"]
    if any(abs(float(size[i]) - float(expected[i])) > 1e-5 for i in range(3)):
        raise RuntimeError(f"assembly extent mismatch: {tuple(size)} vs GT {tuple(expected)}")

    cam = setup_preview_scene(lo, hi)

    # Save the editable project before rendering.
    BLEND_DIR.mkdir(parents=True, exist_ok=True)
    blend_path = BLEND_DIR / "aircraft_fuselage_assembly.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print("BLEND", blend_path)

    render_view(cam, PROCESSED / "blender_preview_side.png", (0.0, -1.1, 0.0), (0.0, 0.0, 0.0), ortho=0.82)
    render_view(cam, PROCESSED / "blender_preview_top.png", (0.0, 0.0, 1.1), (0.0, 0.0, 0.0), ortho=0.82, up="Y")
    render_view(cam, PROCESSED / "blender_preview_front_quarter.png", (0.78, -0.82, 0.52), (0.0, 0.0, 0.0), lens=62.0)
    render_view(cam, PROCESSED / "blender_preview_rear_quarter.png", (-0.78, -0.82, 0.52), (0.0, 0.0, 0.0), lens=62.0)

    # Export a single combined OBJ in aircraft_local coordinates (Z-up).
    bpy.ops.object.select_all(action="DESELECT")
    for obj in active_objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = active_objects[0]
    bpy.ops.object.duplicate()
    duplicates = [o for o in bpy.context.selected_objects]
    for obj in duplicates:
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.join()
    merged = bpy.context.object
    merged.name = "AircraftFuselage_export"
    obj_path = PROCESSED / "aircraft_fuselage_blender.obj"
    bpy.ops.wm.obj_export(
        filepath=str(obj_path),
        export_selected_objects=True,
        apply_modifiers=True,
        forward_axis="Y",
        up_axis="Z",
        global_scale=1.0,
        export_uv=False,
        export_normals=True,
        export_materials=False,
        export_triangulated_mesh=True,
    )
    print("OBJ", obj_path)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))


if __name__ == "__main__":
    main()
