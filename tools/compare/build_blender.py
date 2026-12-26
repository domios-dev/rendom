"""Build a Blender 4.5+ .blend scene from a RENDOM compare export folder.

Runs headless on CPU only (`--background --factory-startup`) and NEVER renders
or touches user preferences.

Usage:
    blender --background --factory-startup --python tools/compare/build_blender.py -- \\
        --export <export_dir> --out <scene.blend> \\
        [--engine eevee|cycles] [--mode flat|pbr] [--frame N] [--verify-out verify.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Quaternion, Vector


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser(description="Build a Blender scene from a RENDOM compare export folder.")
    p.add_argument("--export", required=True, help="Export folder created by export_scene.py")
    p.add_argument("--out", required=True, help="Output .blend path")
    p.add_argument("--engine", choices=("eevee", "cycles"), default="eevee")
    p.add_argument("--mode", choices=("flat", "pbr"), default="flat")
    p.add_argument("--frame", type=int, default=None, help="Active frame to select (default: first exported frame)")
    p.add_argument("--verify-out", default=None, help="Optional JSON path for 20-point geometry/camera/light check")
    p.add_argument("--tol-m", type=float, default=2e-3, help="World-space tolerance in metres")
    p.add_argument("--tol-uv", type=float, default=1e-3, help="Screen UV tolerance")
    return p.parse_args(argv)


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _basis_from_neg_z(ray_dir: list[float]) -> Matrix:
    """Builds a 3x3 rotation matrix whose local -Z axis points along ray_dir."""
    fwd = Vector(ray_dir).normalized()
    if fwd.length < 1e-8:
        fwd = Vector((0.0, 0.0, -1.0))
    up_hint = Vector((0.0, 1.0, 0.0)) if abs(fwd.z) > 0.99 else Vector((0.0, 0.0, 1.0))
    right = fwd.cross(up_hint).normalized()
    up = right.cross(fwd).normalized()
    # Columns: +X = right, +Y = up, +Z = -fwd (so -Z = +fwd)
    return Matrix((
        (right.x, up.x, -fwd.x),
        (right.y, up.y, -fwd.y),
        (right.z, up.z, -fwd.z),
    ))


def _camera_matrix(cam: dict[str, Any]) -> Matrix:
    """Builds exact 4x4 camera matrix_world matching RENDOM Camera::axes."""
    right = Vector(cam["axes"]["right"]).normalized()
    fwd = Vector(cam["axes"]["forward"]).normalized()
    up = Vector(cam["axes"]["up"]).normalized()
    pos = Vector(cam["pos"])
    return Matrix((
        (right.x, up.x, -fwd.x, pos.x),
        (right.y, up.y, -fwd.y, pos.y),
        (right.z, up.z, -fwd.z, pos.z),
        (0.0, 0.0, 0.0, 1.0),
    ))


def _configure_render_settings(
    scene: bpy.types.Scene,
    data: dict[str, Any],
    engine: str,
    mode: str,
) -> None:
    w, h = int(data["frame"][0]), int(data["frame"][1])
    rate = data.get("rate", [24, 1])
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.fps = int(rate[0])
    scene.render.fps_base = float(rate[1])
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"

    # Match RENDOM linear->display without AgX shifting flat-tone colours
    scene.display_settings.display_device = "sRGB"
    scene.view_settings.view_transform = "Standard" if mode == "flat" else "AgX"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    # Use GPU compositor in Blender 4.5+ for fast flat-tone & outline passes
    try:
        scene.render.compositor_device = "GPU"
    except Exception:
        pass
    scene.render.image_settings.compression = 15

    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_normal = True
    vl.use_pass_object_index = True
    vl.use_pass_material_index = True

    if engine == "eevee":
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.eevee.taa_render_samples = 16 if mode == "flat" else 32
        scene.eevee.use_shadows = True
        scene.eevee.use_raytracing = mode == "pbr"
    else:
        # Enable Cycles in-memory ONLY (never save_userpref, never call get_devices() while card is busy)
        if "cycles" not in bpy.context.preferences.addons:
            bpy.ops.preferences.addon_enable(module="cycles")
        scene.render.engine = "CYCLES"
        scene.cycles.device = "GPU"
        cycles_addon = bpy.context.preferences.addons.get("cycles")
        if cycles_addon is not None:
            try:
                cycles_addon.preferences.compute_device_type = "OPTIX"
            except Exception:
                pass
        scene.render.use_persistent_data = True
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.015
        scene.cycles.use_denoising = mode != "flat"
        try:
            scene.cycles.denoising_use_gpu = True
        except Exception:
            pass
        for dn in ("OPTIX", "OPENIMAGEDENOISE"):
            try:
                scene.cycles.denoiser = dn
                break
            except Exception:
                pass
        if mode == "flat":
            scene.cycles.samples = 16
            scene.cycles.max_bounces = 0
            scene.cycles.diffuse_bounces = 0
            scene.cycles.glossy_bounces = 0
            scene.cycles.transmission_bounces = 0
            scene.cycles.volume_bounces = 0
            scene.cycles.transparent_max_bounces = 2
            vl.use_pass_diffuse_direct = True
            vl.use_pass_emit = True
            vl.use_pass_environment = True
        else:
            scene.cycles.samples = 32
            scene.cycles.max_bounces = 2
            scene.cycles.diffuse_bounces = 2
            scene.cycles.glossy_bounces = 2
            scene.cycles.transmission_bounces = 2
            scene.cycles.volume_bounces = 0
            scene.cycles.transparent_max_bounces = 4


def _import_glb_as_mesh(glb_path: Path, mesh_name: str) -> bpy.types.Mesh:
    """Imports a .glb once and collapses its mesh nodes into one Mesh in RENDOM local space."""
    before_objs = set(bpy.data.objects)
    before_meshes = set(bpy.data.meshes)
    bpy.ops.import_scene.gltf(filepath=str(glb_path.resolve()))
    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    bpy.context.view_layer.update()

    mesh_objs = [o for o in new_objs if o.type == "MESH" and o.data is not None]
    if not mesh_objs:
        # Clean up empties and return an empty mesh
        for o in new_objs:
            bpy.data.objects.remove(o, do_unlink=True)
        return bpy.data.meshes.new(mesh_name)

    # Bake each mesh object's world transform (from glTF node hierarchy) into its own Mesh data
    baked_objs: list[bpy.types.Object] = []
    for o in mesh_objs:
        mw = o.matrix_world.copy()
        mcopy = o.data.copy()
        if mw != Matrix.Identity(4):
            mcopy.transform(mw)
            mcopy.update()
        o.parent = None
        o.matrix_world = Matrix.Identity(4)
        o.data = mcopy
        baked_objs.append(o)

    if len(baked_objs) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for o in baked_objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = baked_objs[0]
        bpy.ops.object.join()
        result_mesh = baked_objs[0].data
    else:
        result_mesh = baked_objs[0].data

    result_mesh.name = mesh_name
    result_mesh.use_fake_user = True  # Keep alive while we remove temporary import objects

    # Remove all temporary imported objects & unreferenced meshes
    for o in list(bpy.data.objects):
        if o not in before_objs:
            bpy.data.objects.remove(o, do_unlink=True)
    for m in list(bpy.data.meshes):
        if m not in before_meshes and m != result_mesh and m.users == 0:
            bpy.data.meshes.remove(m)

    result_mesh.use_fake_user = False
    return result_mesh


def _populate_color_ramp(ramp: bpy.types.ColorRamp, steps: list[dict[str, Any]]) -> None:
    ramp.interpolation = "CONSTANT"
    # Sort and clamp stop positions to [0, 1]
    clean = sorted(steps, key=lambda s: float(s["edge"]))
    if not clean:
        clean = [{"edge": 0.0, "colour": [0.5, 0.5, 0.5]}]
    # Ensure first stop is at 0.0
    while len(ramp.elements) > 1:
        ramp.elements.remove(ramp.elements[-1])
    for idx, st in enumerate(clean):
        pos = max(0.0, min(1.0, float(st["edge"])))
        if idx == 0:
            elem = ramp.elements[0]
            elem.position = 0.0
        else:
            elem = ramp.elements.new(pos)
        c = st["colour"]
        elem.color = (float(c[0]), float(c[1]), float(c[2]), 1.0)


def _build_materials(
    export_dir: Path,
    data: dict[str, Any],
    engine: str,
    mode: str,
) -> tuple[dict[str, bpy.types.Material], list[dict[str, Any]]]:
    mats: dict[str, bpy.types.Material] = {}
    tone_meta: list[dict[str, Any]] = []

    for idx, row in enumerate(data.get("tones", []), start=1):
        name = row["look"]
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
        mat.pass_index = idx
        nt = mat.node_tree
        nt.nodes.clear()

        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (600, 0)

        shines = float(row.get("shines", 0.0)) > 0.0
        base = row.get("base_colour", [0.5, 0.5, 0.5])
        steps = row.get("steps", [{"step": 0, "edge": 0.0, "colour": base}])
        surface_mode = row.get("surface_mode", "flat_tones")
        pattern_carrier = row.get("pattern_carrier", "none")
        pattern_tex = row.get("pattern_texture")
        is_pattern_baked = (surface_mode == "pattern") and (pattern_carrier in ("vertex_colours", "texture_png"))

        def _pattern_source_socket() -> Any | None:
            if pattern_carrier == "vertex_colours":
                vc = nt.nodes.new("ShaderNodeVertexColor")
                vc.location = (-100, 0)
                return vc.outputs["Color"]
            if pattern_carrier == "texture_png" and pattern_tex:
                img_path = (export_dir / pattern_tex).resolve()
                if img_path.is_file():
                    tex = nt.nodes.new("ShaderNodeTexImage")
                    tex.location = (-120, 0)
                    tex.image = bpy.data.images.load(str(img_path), check_existing=True)
                    return tex.outputs["Color"]
            return None

        rim_col = row.get("rim_colour")
        rim_blend = float(row.get("rim_blend", 0.22))

        if mode == "flat":
            pat_sock = _pattern_source_socket() if is_pattern_baked else None
            if rim_col is not None:
                # Stylized flat silhouette + razor-thin hard Fresnel rim (matches RENDOM proof_man)
                lw = nt.nodes.new("ShaderNodeLayerWeight")
                lw.location = (-320, 120)
                lw.inputs["Blend"].default_value = rim_blend

                gt = nt.nodes.new("ShaderNodeMath")
                gt.operation = "GREATER_THAN"
                gt.location = (-120, 120)
                gt.inputs[1].default_value = float(row.get("rim_threshold", 0.55))

                mix_c = nt.nodes.new("ShaderNodeMix")
                mix_c.data_type = "RGBA"
                mix_c.location = (80, 0)
                mix_c.inputs[6].default_value = (float(base[0]), float(base[1]), float(base[2]), 1.0)
                mix_c.inputs[7].default_value = (float(rim_col[0]), float(rim_col[1]), float(rim_col[2]), 1.0)

                em = nt.nodes.new("ShaderNodeEmission")
                em.location = (300, 0)
                em.inputs["Strength"].default_value = 1.0

                nt.links.new(lw.outputs["Facing"], gt.inputs[0])
                nt.links.new(gt.outputs["Value"], mix_c.inputs["Factor"])
                nt.links.new(mix_c.outputs[2], em.inputs["Color"])
                nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
                shines = True
            elif pat_sock is not None:
                # Baked pattern (COLOR_0 or TEXCOORD_0 + PNG): emit directly so EEVEE and Cycles
                # display identical painted colours without re-quantizing through light steps.
                em = nt.nodes.new("ShaderNodeEmission")
                em.location = (220, 0)
                em.inputs["Strength"].default_value = 1.0
                nt.links.new(pat_sock, em.inputs["Color"])
                nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            elif shines:
                em = nt.nodes.new("ShaderNodeEmission")
                em.location = (200, 0)
                em.inputs["Color"].default_value = (base[0], base[1], base[2], 1.0)
                em.inputs["Strength"].default_value = 1.0
                nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            elif engine == "eevee":
                diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
                diff.location = (-400, 0)
                diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
                diff.inputs["Roughness"].default_value = 0.0

                s2rgb = nt.nodes.new("ShaderNodeShaderToRGB")
                s2rgb.location = (-200, 0)

                bw = nt.nodes.new("ShaderNodeRGBToBW")
                bw.location = (0, 0)

                ramp_node = nt.nodes.new("ShaderNodeValToRGB")
                ramp_node.location = (180, 0)
                _populate_color_ramp(ramp_node.color_ramp, steps)

                em = nt.nodes.new("ShaderNodeEmission")
                em.location = (420, 0)
                em.inputs["Strength"].default_value = 1.0

                nt.links.new(diff.outputs["BSDF"], s2rgb.inputs["Shader"])
                nt.links.new(s2rgb.outputs["Color"], bw.inputs["Color"])
                nt.links.new(bw.outputs["Val"], ramp_node.inputs["Fac"])
                nt.links.new(ramp_node.outputs["Color"], em.inputs["Color"])
                nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
            else:
                # Cycles GPU-friendly flat tone: pure-white Diffuse BSDF, quantized in Compositor
                # via DiffDir + IndexMA (avoids EEVEE-only ShaderToRGB and slow CPU OSL).
                diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
                diff.location = (200, 0)
                diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
                diff.inputs["Roughness"].default_value = 0.0
                nt.links.new(diff.outputs["BSDF"], out.inputs["Surface"])
        else:
            # Fast PBR mode
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.location = (200, 0)
            pat_sock = _pattern_source_socket() if is_pattern_baked else None
            if pat_sock is not None:
                nt.links.new(pat_sock, bsdf.inputs["Base Color"])
            else:
                bsdf.inputs["Base Color"].default_value = (base[0], base[1], base[2], 1.0)
            bsdf.inputs["Roughness"].default_value = float(row.get("roughness", 0.6))
            bsdf.inputs["Metallic"].default_value = float(row.get("metal", 0.0))
            if shines:
                bsdf.inputs["Emission Color"].default_value = (base[0], base[1], base[2], 1.0)
                bsdf.inputs["Emission Strength"].default_value = 1.0
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        mats[name] = mat
        tone_meta.append({
            "look": name,
            "pass_index": idx,
            "shines": shines or is_pattern_baked,
            "steps": steps,
        })

    # Fallback material for objects referencing an undeclared look (e.g. "mesh_colours")
    if "mesh_colours" not in mats:
        m = bpy.data.materials.new(name="mesh_colours")
        m.use_nodes = True
        m.pass_index = len(tone_meta) + 1
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        out.location = (400, 0)
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.location = (-200, 0)
        if mode == "flat":
            em = nt.nodes.new("ShaderNodeEmission")
            em.location = (100, 0)
            em.inputs["Strength"].default_value = 1.0
            nt.links.new(vc.outputs["Color"], em.inputs["Color"])
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        else:
            diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
            diff.location = (0, 0)
            nt.links.new(vc.outputs["Color"], diff.inputs["Color"])
            nt.links.new(diff.outputs["BSDF"], out.inputs["Surface"])
        mats["mesh_colours"] = m

    return mats, tone_meta


def _build_compositor(
    scene: bpy.types.Scene,
    data: dict[str, Any],
    tone_meta: list[dict[str, Any]],
    engine: str,
    mode: str,
) -> None:
    if mode != "flat":
        scene.use_nodes = False
        return

    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()

    rl = nt.nodes.new("CompositorNodeRLayers")
    rl.location = (-800, 0)

    comp = nt.nodes.new("CompositorNodeComposite")
    comp.location = (1200, 0)

    if engine == "cycles":
        # 1. Start with Environment + Emit (sky & shining lamps/panes)
        bg_add = nt.nodes.new("CompositorNodeMixRGB")
        bg_add.blend_type = "ADD"
        bg_add.location = (-400, 300)
        nt.links.new(rl.outputs["Env"], bg_add.inputs[1])
        nt.links.new(rl.outputs["Emit"], bg_add.inputs[2])
        accum_socket = bg_add.outputs["Image"]

        # 2. Direct irradiance scalar from DiffDir pass (albedo = 1.0, max_bounces = 0)
        lum = nt.nodes.new("CompositorNodeRGBToBW")
        lum.location = (-500, -100)
        nt.links.new(rl.outputs["DiffDir"], lum.inputs["Image"])

        # 3. Quantize per-material look via ColorRamp(CONSTANT) + IDMask(IndexMA)
        y_off = 0
        x_step = 0
        for item in tone_meta:
            if item["shines"]:
                continue
            ramp = nt.nodes.new("CompositorNodeValToRGB")
            ramp.location = (-200 + x_step, -200 - y_off)
            _populate_color_ramp(ramp.color_ramp, item["steps"])
            nt.links.new(lum.outputs["Val"], ramp.inputs["Fac"])

            mask = nt.nodes.new("CompositorNodeIDMask")
            mask.index = int(item["pass_index"])
            mask.use_antialiasing = True
            mask.location = (-200 + x_step, -40 - y_off)
            nt.links.new(rl.outputs["IndexMA"], mask.inputs["ID value"])

            mix = nt.nodes.new("CompositorNodeMixRGB")
            mix.blend_type = "MIX"
            mix.location = (100 + x_step, 200 - y_off)
            nt.links.new(mask.outputs["Alpha"], mix.inputs["Fac"])
            nt.links.new(accum_socket, mix.inputs[1])
            nt.links.new(ramp.outputs["Image"], mix.inputs[2])
            accum_socket = mix.outputs["Image"]
            y_off += 140
            x_step += 40
        base_image = accum_socket
    else:
        # EEVEE already quantized per-material via ShaderNodeShaderToRGB
        base_image = rl.outputs["Image"]

    # 4. 1-pixel outlines matching RENDOM clay.slang (Depth + Normal + optional ObjectID)
    outline = data.get("outline", {})
    line_dark = float(outline.get("line_dark", 0.35))
    if line_dark > 0.0:
        edge_sockets = []

        # Depth edge (available in both EEVEE Next and Cycles) — clamp far sky (> 250 m) so sky backdrops never band
        if "Depth" in rl.outputs:
            d_clamp = nt.nodes.new("CompositorNodeMath")
            d_clamp.operation = "MINIMUM"
            d_clamp.inputs[1].default_value = 250.0
            d_clamp.location = (260, -40)
            nt.links.new(rl.outputs["Depth"], d_clamp.inputs[0])

            d_edge = nt.nodes.new("CompositorNodeFilter")
            d_edge.filter_type = "SOBEL"
            d_edge.location = (400, -40)
            nt.links.new(d_clamp.outputs["Value"], d_edge.inputs["Image"])

            d_bw = nt.nodes.new("CompositorNodeRGBToBW")
            d_bw.location = (560, -40)
            nt.links.new(d_edge.outputs["Image"], d_bw.inputs["Image"])

            d_thr = nt.nodes.new("CompositorNodeMath")
            d_thr.operation = "GREATER_THAN"
            d_thr.inputs[1].default_value = max(0.05, float(outline.get("depth_factor", 6.0)) * 0.05)
            d_thr.location = (700, -40)
            nt.links.new(d_bw.outputs["Val"], d_thr.inputs[0])
            edge_sockets.append(d_thr.outputs["Value"])

        # Normal edge (available in both EEVEE Next and Cycles)
        if "Normal" in rl.outputs:
            n_edge = nt.nodes.new("CompositorNodeFilter")
            n_edge.filter_type = "SOBEL"
            n_edge.location = (400, -200)
            nt.links.new(rl.outputs["Normal"], n_edge.inputs["Image"])

            n_bw = nt.nodes.new("CompositorNodeRGBToBW")
            n_bw.location = (560, -200)
            nt.links.new(n_edge.outputs["Image"], n_bw.inputs["Image"])

            n_thr = nt.nodes.new("CompositorNodeMath")
            n_thr.operation = "GREATER_THAN"
            n_thr.inputs[1].default_value = max(0.05, 1.0 - float(outline.get("normal_dot", 0.8)))
            n_thr.location = (700, -200)
            nt.links.new(n_bw.outputs["Val"], n_thr.inputs[0])
            edge_sockets.append(n_thr.outputs["Value"])

        # Object ID edge (available in Cycles)
        if "IndexOB" in rl.outputs:
            id_edge = nt.nodes.new("CompositorNodeFilter")
            id_edge.filter_type = "SOBEL"
            id_edge.location = (400, -360)
            nt.links.new(rl.outputs["IndexOB"], id_edge.inputs["Image"])

            id_bw = nt.nodes.new("CompositorNodeRGBToBW")
            id_bw.location = (560, -360)
            nt.links.new(id_edge.outputs["Image"], id_bw.inputs["Image"])

            id_thr = nt.nodes.new("CompositorNodeMath")
            id_thr.operation = "GREATER_THAN"
            id_thr.inputs[1].default_value = 0.05
            id_thr.location = (700, -360)
            nt.links.new(id_bw.outputs["Val"], id_thr.inputs[0])
            edge_sockets.append(id_thr.outputs["Value"])

        if edge_sockets:
            comb = edge_sockets[0]
            for idx_e, sock in enumerate(edge_sockets[1:]):
                m_node = nt.nodes.new("CompositorNodeMath")
                m_node.operation = "MAXIMUM"
                m_node.location = (860 + idx_e * 120, -220)
                nt.links.new(comb, m_node.inputs[0])
                nt.links.new(sock, m_node.inputs[1])
                comb = m_node.outputs["Value"]

            width_px = float(outline.get("width_px", 1.0))
            if width_px >= 1.5:
                dil = nt.nodes.new("CompositorNodeDilateErode")
                dil.mode = "STEP"
                dil.distance = int(round(width_px - 1.0))
                dil.location = (1020, -220)
                nt.links.new(comb, dil.inputs["Mask"])
                comb = dil.outputs["Mask"]

            if outline.get("source") == "measured" and outline.get("colour"):
                oc = outline["colour"]
                mix_out = nt.nodes.new("CompositorNodeMixRGB")
                mix_out.blend_type = "MIX"
                mix_out.inputs[2].default_value = (float(oc[0]), float(oc[1]), float(oc[2]), 1.0)
                mix_out.location = (1260, 80)
                nt.links.new(comb, mix_out.inputs["Fac"])
                nt.links.new(base_image, mix_out.inputs[1])
                nt.links.new(mix_out.outputs["Image"], comp.inputs["Image"])
            else:
                scale_dark = nt.nodes.new("CompositorNodeMath")
                scale_dark.operation = "MULTIPLY"
                scale_dark.inputs[1].default_value = line_dark
                scale_dark.location = (1020, -80)
                nt.links.new(comb, scale_dark.inputs[0])

                inv = nt.nodes.new("CompositorNodeMath")
                inv.operation = "SUBTRACT"
                inv.inputs[0].default_value = 1.0
                inv.location = (1140, -80)
                nt.links.new(scale_dark.outputs["Value"], inv.inputs[1])

                mul = nt.nodes.new("CompositorNodeMixRGB")
                mul.blend_type = "MULTIPLY"
                mul.inputs["Fac"].default_value = 1.0
                mul.location = (1260, 80)
                nt.links.new(base_image, mul.inputs[1])
                nt.links.new(inv.outputs["Value"], mul.inputs[2])
                nt.links.new(mul.outputs["Image"], comp.inputs["Image"])
        else:
            nt.links.new(base_image, comp.inputs["Image"])
    else:
        nt.links.new(base_image, comp.inputs["Image"])


def _build_world(scene: bpy.types.Scene, frame_data: dict[str, Any], mode: str) -> None:
    sky = frame_data.get("sky")
    fog = frame_data.get("fog")
    world = bpy.data.worlds.new(name="RendomSky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (400, 0)
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (150, 100)

    if sky:
        horizon = sky.get("low", sky.get("horizon", [0.22, 0.25, 0.30]))
        zenith = sky.get("high", sky.get("zenith", [0.06, 0.08, 0.14]))
        raw_fill = sky.get("fill", [0.0, 0.0, 0.0])
        if isinstance(raw_fill, list):
            fill_rgb = [float(raw_fill[i]) if i < len(raw_fill) else 0.0 for i in range(3)]
        else:
            fval = float(raw_fill)
            fill_rgb = [fval, fval, fval]

        tex = nt.nodes.new("ShaderNodeTexCoord")
        tex.location = (-550, 120)
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep.location = (-360, 120)
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.clamp_factor = True
        mix.location = (-160, 120)
        mix.inputs[6].default_value = (float(horizon[0]), float(horizon[1]), float(horizon[2]), 1.0)
        mix.inputs[7].default_value = (float(zenith[0]), float(zenith[1]), float(zenith[2]), 1.0)
        nt.links.new(tex.outputs["Generated"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["Z"], mix.inputs["Factor"])

        # Camera sees sky gradient (low..high); scene lighting sees ambient fill (matching RENDOM light.sky)
        lp = nt.nodes.new("ShaderNodeLightPath")
        lp.location = (-160, 320)

        bg_cam = nt.nodes.new("ShaderNodeBackground")
        bg_cam.location = (80, 160)
        bg_cam.inputs["Strength"].default_value = 1.0
        nt.links.new(mix.outputs[2], bg_cam.inputs["Color"])

        bg_fill = nt.nodes.new("ShaderNodeBackground")
        bg_fill.location = (80, -20)
        bg_fill.inputs["Color"].default_value = (fill_rgb[0], fill_rgb[1], fill_rgb[2], 1.0)
        bg_fill.inputs["Strength"].default_value = 1.0

        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        mix_sh.location = (260, 100)
        nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
        nt.links.new(bg_fill.outputs["Background"], mix_sh.inputs[1])
        nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    else:
        bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs["Strength"].default_value = 0.0
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    if fog and (float(fog.get("haze", 0.0)) > 0.0 or float(fog.get("dense", 0.0)) > 0.0):
        world["rendom_fog_haze"] = float(fog.get("haze", 0.0))
        world["rendom_fog_colour"] = list(fog.get("colour", [0.5, 0.5, 0.5]))
        # NOTE: Never attach infinite world VolumeScatter when SUN lights exist (infinite extinction kills sunlight).
        # Bounded fog volumes are created per-scene when needed so SUN + sky stay unattenuated at infinity.


def _build_camera(scene: bpy.types.Scene, frames: list[dict[str, Any]]) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new(name="RendomCamera")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 5000.0

    cam_obj = bpy.data.objects.new(name="RendomCamera", object_data=cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    def apply_cam(c: dict[str, Any]) -> None:
        cam_data.lens = 24.0 / (2.0 * math.tan(math.radians(float(c["vfov"])) * 0.5))
        cam_data.shift_x = float(c["shift"][0])
        cam_data.shift_y = float(c["shift"][1])
        cam_obj.rotation_mode = "QUATERNION"
        mw = _camera_matrix(c)
        loc, rot, _ = mw.decompose()
        cam_obj.location = loc
        cam_obj.rotation_quaternion = rot

    apply_cam(frames[0]["camera"])
    if len(frames) > 1:
        for fr in frames:
            f_idx = int(fr["frame"])
            apply_cam(fr["camera"])
            cam_obj.keyframe_insert(data_path="location", frame=f_idx)
            cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=f_idx)
            cam_data.keyframe_insert(data_path="lens", frame=f_idx)
            cam_data.keyframe_insert(data_path="shift_x", frame=f_idx)
            cam_data.keyframe_insert(data_path="shift_y", frame=f_idx)
        apply_cam(frames[0]["camera"])
    return cam_obj


def _build_lights(scene: bpy.types.Scene, frames: list[dict[str, Any]]) -> dict[str, bpy.types.Object]:
    created: dict[str, bpy.types.Object] = {}
    fr0 = frames[0]

    for l in fr0["lights"]:
        b = l["blender"]
        ldata = bpy.data.lights.new(name=l["name"], type=b["type"])
        ldata.color = tuple(b["color"])
        ldata.energy = float(b["energy"])
        ldata.use_shadow = True
        if b["type"] == "SUN":
            ldata.angle = float(b["angle_rad"])
        elif b["type"] == "POINT":
            ldata.shadow_soft_size = float(b["shadow_soft_size"])
        elif b["type"] == "SPOT":
            ldata.spot_size = float(b["spot_size_rad"])
            ldata.spot_blend = float(b["spot_blend"])
            ldata.shadow_soft_size = float(b["shadow_soft_size"])

        lobj = bpy.data.objects.new(name=l["name"], object_data=ldata)
        lobj.location = Vector(b["location"])
        lobj.rotation_mode = "QUATERNION"
        lobj.rotation_quaternion = _basis_from_neg_z(b["ray_direction"]).to_quaternion()
        scene.collection.objects.link(lobj)
        created[l["name"]] = lobj

    if len(frames) > 1:
        for fr in frames:
            f_idx = int(fr["frame"])
            for l in fr["lights"]:
                lobj = created.get(l["name"])
                if lobj is None:
                    continue
                b = l["blender"]
                lobj.location = Vector(b["location"])
                lobj.rotation_quaternion = _basis_from_neg_z(b["ray_direction"]).to_quaternion()
                lobj.data.energy = float(b["energy"])
                lobj.data.color = tuple(b["color"])
                lobj.keyframe_insert(data_path="location", frame=f_idx)
                lobj.keyframe_insert(data_path="rotation_quaternion", frame=f_idx)
                lobj.data.keyframe_insert(data_path="energy", frame=f_idx)
                lobj.data.keyframe_insert(data_path="color", frame=f_idx)
    return created


def _assign_material(obj: bpy.types.Object, mat: bpy.types.Material | None) -> None:
    if mat is None or obj.data is None:
        return
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _apply_visibility(obj: bpy.types.Object, casts: bool, seen: str) -> None:
    obj.visible_shadow = bool(casts)
    if seen == "direct":
        obj.visible_glossy = False
        obj.visible_diffuse = False
        obj.visible_transmission = False
    elif seen == "mirror":
        obj.visible_camera = False


def _build_objects(
    scene: bpy.types.Scene,
    export_dir: Path,
    data: dict[str, Any],
    mats: dict[str, bpy.types.Material],
    active_frame: int,
) -> tuple[dict[str, bpy.types.Object], dict[str, list[bpy.types.Object]]]:
    mesh_cache: dict[str, bpy.types.Mesh] = {}

    def get_mesh(rel_glb: str, label: str) -> bpy.types.Mesh:
        if rel_glb not in mesh_cache:
            mesh_cache[rel_glb] = _import_glb_as_mesh(export_dir / rel_glb, label)
        return mesh_cache[rel_glb]

    # Pre-bake model body meshes (in model space, centered at copy origin) so copies share 1 mesh data-block
    model_body_meshes: dict[tuple[str, str], tuple[bpy.types.Mesh, dict[str, Any]]] = {}
    for m_name, bodies in data.get("models", {}).items():
        for b in bodies:
            base_m = get_mesh(b["mesh_glb"], f"model_{m_name}_{b['name']}")
            baked = base_m.copy()
            baked.name = f"baked_{m_name}_{b['name']}"
            b_origin = Vector(b.get("world_origin", b["at"]))
            b_rot = Euler((0.0, 0.0, math.radians(float(b.get("yaw", 0.0)))), "XYZ").to_matrix().to_4x4()
            sc = b["scale"]
            b_scale = Matrix.Diagonal((float(sc[0]), float(sc[1]), float(sc[2]), 1.0))
            m_body = Matrix.Translation(b_origin) @ b_rot @ b_scale
            if m_body != Matrix.Identity(4):
                baked.transform(m_body)
                baked.update()
            mat = mats.get(b.get("look", "mesh_colours")) or mats.get("mesh_colours")
            if mat is not None:
                baked.materials.clear()
                baked.materials.append(mat)
            model_body_meshes[(m_name, b["name"])] = (baked, b)

    placed_objects: dict[str, bpy.types.Object] = {}
    copy_samples: dict[str, list[bpy.types.Object]] = {}
    lean_anchor: bpy.types.Object | None = None
    next_pass_index = 1

    for obj_def in data.get("objects", []):
        name = obj_def["name"]
        kind = obj_def["kind"]
        look = obj_def.get("look", "mesh_colours")
        mat = mats.get(look) or mats.get("mesh_colours")
        casts = bool(obj_def.get("casts", True))
        seen = str(obj_def.get("seen", "both"))

        if kind == "skinned_mesh":
            # Preserve Armature, Skinned Mesh, Walk Action, and multi-part material slots
            before_objs = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str((export_dir / obj_def["mesh_glb"]).resolve()))
            new_objs = [o for o in bpy.data.objects if o not in before_objs]
            bpy.context.view_layer.update()

            holder = bpy.data.objects.new(name=name, object_data=None)
            holder.location = Vector(obj_def["world_origin"])
            holder.rotation_mode = "QUATERNION"
            if "rotation_quat" in obj_def:
                rq = obj_def["rotation_quat"]
                holder.rotation_quaternion = Quaternion((float(rq[0]), float(rq[1]), float(rq[2]), float(rq[3]))).normalized()
            else:
                holder.rotation_quaternion = Euler((0.0, 0.0, math.radians(float(obj_def.get("yaw", 0.0)))), "XYZ").to_quaternion()
            sc = obj_def["scale"]
            holder.scale = Vector((float(sc[0]), float(sc[1]), float(sc[2])))
            scene.collection.objects.link(holder)

            part_map: dict[str, str] = obj_def.get("parts") or {}
            mesh_child: bpy.types.Object | None = None
            for o in new_objs:
                if o.parent is None:
                    o.parent = holder
                if o.type == "MESH" and o.data is not None:
                    o.pass_index = next_pass_index
                    _apply_visibility(o, casts, seen)
                    if o.data.materials:
                        for s_idx, orig_mat in enumerate(list(o.data.materials)):
                            slot_name = orig_mat.name.split(".")[0] if orig_mat else ""
                            look_name = part_map.get(slot_name, look)
                            mapped = mats.get(look_name) or mat
                            if mapped is not None:
                                o.data.materials[s_idx] = mapped
                    else:
                        _assign_material(o, mat)
                    mesh_child = o
            next_pass_index += 1

            # Optional per-frame world root keyframes (for skeletal walk along a path)
            for ft in obj_def.get("frame_transforms") or []:
                f_idx = int(ft["frame"])
                holder.location = Vector(ft["location"])
                rq = ft["rotation_quat"]
                holder.rotation_quaternion = Quaternion((float(rq[0]), float(rq[1]), float(rq[2]), float(rq[3]))).normalized()
                holder.keyframe_insert(data_path="location", frame=f_idx)
                holder.keyframe_insert(data_path="rotation_quaternion", frame=f_idx)
            placed_objects[name] = mesh_child if mesh_child is not None else holder

        elif kind in ("mesh", "solid", "plane", "pieces", "field_proxy"):
            base_mesh = get_mesh(obj_def["mesh_glb"], f"mesh_{name}")
            # Duplicate mesh data-block only if another object already bound a different material
            if base_mesh.materials and (mat is None or base_mesh.materials[0] != mat):
                mesh_data = base_mesh.copy()
                mesh_data.name = f"mesh_{name}"
            else:
                mesh_data = base_mesh
            o = bpy.data.objects.new(name=name, object_data=mesh_data)
            o.location = Vector(obj_def["world_origin"])
            o.rotation_mode = "QUATERNION" if obj_def.get("frame_transforms") else "XYZ"
            if obj_def.get("frame_transforms"):
                ft0 = obj_def["frame_transforms"][0]
                o.location = Vector(ft0["location"])
                rq = ft0["rotation_quat"]
                o.rotation_quaternion = Quaternion((float(rq[0]), float(rq[1]), float(rq[2]), float(rq[3]))).normalized()
            else:
                o.rotation_euler = Euler((0.0, 0.0, math.radians(float(obj_def.get("yaw", 0.0)))), "XYZ")
            sc = obj_def["scale"]
            o.scale = Vector((float(sc[0]), float(sc[1]), float(sc[2])))
            o.pass_index = next_pass_index
            next_pass_index += 1
            _assign_material(o, mat)
            _apply_visibility(o, casts, seen)
            scene.collection.objects.link(o)
            for ft in obj_def.get("frame_transforms") or []:
                f_idx = int(ft["frame"])
                o.location = Vector(ft["location"])
                rq = ft["rotation_quat"]
                o.rotation_quaternion = Quaternion((float(rq[0]), float(rq[1]), float(rq[2]), float(rq[3]))).normalized()
                o.keyframe_insert(data_path="location", frame=f_idx)
                o.keyframe_insert(data_path="rotation_quaternion", frame=f_idx)
            placed_objects[name] = o

        elif kind == "mesh_sequence":
            frame_glbs: dict[str, str] = obj_def.get("frame_glbs", {})
            seq_col = bpy.data.collections.new(f"seq_{name}")
            scene.collection.children.link(seq_col)
            frame_keys = sorted(int(k) for k in frame_glbs.keys())
            active_obj: bpy.types.Object | None = None
            for f_idx in frame_keys:
                rel_f = frame_glbs[str(f_idx)]
                mesh_data = get_mesh(rel_f, f"mesh_{name}_f{f_idx:05d}")
                o = bpy.data.objects.new(name=f"{name}_f{f_idx:05d}", object_data=mesh_data)
                o.location = Vector(obj_def["world_origin"])
                o.rotation_mode = "XYZ"
                o.rotation_euler = Euler((0.0, 0.0, math.radians(float(obj_def.get("yaw", 0.0)))), "XYZ")
                sc = obj_def["scale"]
                o.scale = Vector((float(sc[0]), float(sc[1]), float(sc[2])))
                o.pass_index = next_pass_index
                _assign_material(o, mat)
                _apply_visibility(o, casts, seen)
                seq_col.objects.link(o)
                for fk in frame_keys:
                    hidden = fk != f_idx
                    o.hide_viewport = hidden
                    o.hide_render = hidden
                    o.keyframe_insert(data_path="hide_viewport", frame=fk)
                    o.keyframe_insert(data_path="hide_render", frame=fk)
                if f_idx == active_frame or active_obj is None:
                    active_obj = o
            next_pass_index += 1
            if active_obj is not None:
                placed_objects[name] = active_obj

        elif kind == "copies":
            inst_data = json.loads((export_dir / obj_def["instance_json"]).read_text(encoding="utf-8"))
            of_models: list[str] = inst_data.get("of", [])
            rows: list[dict[str, Any]] = inst_data.get("instances", [])
            copies_col = bpy.data.collections.new(f"copies_{name}")
            scene.collection.children.link(copies_col)
            samples: list[bpy.types.Object] = []

            for r_idx, row in enumerate(rows):
                if not of_models:
                    continue
                m_name = of_models[int(row["variant"]) % len(of_models)]
                bodies = data.get("models", {}).get(m_name, [])
                pos = Vector(row["pos"])
                t = row["turn"]  # RENDOM [qx, qy, qz, qw] -> Blender Quaternion((qw, qx, qy, qz))
                quat = Quaternion((float(t[3]), float(t[0]), float(t[1]), float(t[2]))).normalized()
                sc = float(row["scale"])
                lx, ly = float(row["lean"][0]), float(row["lean"][1])
                has_lean = abs(lx) > 1e-6 or abs(ly) > 1e-6

                for b_idx, b in enumerate(bodies):
                    baked_mesh, b_meta = model_body_meshes[(m_name, b["name"])]
                    co = bpy.data.objects.new(name=f"{name}_{r_idx}_{b_idx}", object_data=baked_mesh)
                    co.pass_index = next_pass_index
                    _apply_visibility(co, bool(b_meta.get("casts", casts)), seen)
                    if has_lean:
                        if lean_anchor is None:
                            lean_anchor = bpy.data.objects.new(name="_rendom_lean_anchor", object_data=None)
                            scene.collection.objects.link(lean_anchor)
                        shear = Matrix((
                            (1.0, 0.0, lx, 0.0),
                            (0.0, 1.0, ly, 0.0),
                            (0.0, 0.0, 1.0, 0.0),
                            (0.0, 0.0, 0.0, 1.0),
                        ))
                        m_copy = Matrix.Translation(pos) @ shear @ quat.to_matrix().to_4x4() @ Matrix.Diagonal((sc, sc, sc, 1.0))
                        co.parent = lean_anchor
                        co.matrix_parent_inverse = m_copy
                        co.matrix_basis = Matrix.Identity(4)
                    else:
                        co.location = pos
                        co.rotation_mode = "QUATERNION"
                        co.rotation_quaternion = quat
                        co.scale = Vector((sc, sc, sc))
                    copies_col.objects.link(co)
                    if b_idx == 0 and len(samples) < 4:
                        samples.append(co)
            next_pass_index += 1
            copy_samples[name] = samples

    return placed_objects, copy_samples


def _world_aabb(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    lo = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    hi = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return lo, hi


def _verify_scene(
    scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    lights: dict[str, bpy.types.Object],
    placed_objects: dict[str, bpy.types.Object],
    copy_samples: dict[str, list[bpy.types.Object]],
    data: dict[str, Any],
    tol_m: float,
    tol_uv: float,
) -> dict[str, Any]:
    bpy.context.view_layer.update()
    results: list[dict[str, Any]] = []
    max_world_err = 0.0
    max_uv_err = 0.0
    failed = 0

    for pt in data.get("verify_points", []):
        kind = pt["kind"]
        expected = Vector(pt["rendom_world"])
        world_err = 0.0
        uv_err = 0.0
        actual_world: list[float] | None = None
        note = ""

        if kind == "camera_pos":
            actual = cam_obj.matrix_world.translation
            actual_world = list(actual)
            world_err = (actual - expected).length

        elif kind == "camera_target":
            cam_pos = cam_obj.matrix_world.translation
            cam_fwd = -(cam_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
            exp_fwd = (expected - cam_pos).normalized()
            world_err = (cam_fwd - exp_fwd).length
            actual_world = list(cam_pos + cam_fwd * (expected - cam_pos).length)

        elif kind == "light_place":
            lobj = lights.get(pt["light_name"])
            if lobj is None:
                world_err = 999.0
                note = "missing light"
            else:
                actual = lobj.matrix_world.translation
                actual_world = list(actual)
                world_err = (actual - expected).length

        elif kind == "light_dir":
            lobj = lights.get(pt["light_name"])
            if lobj is None:
                world_err = 999.0
                note = "missing light"
            else:
                ray_dir = -(lobj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
                actual_world = list(ray_dir)
                world_err = (ray_dir - expected.normalized()).length

        elif kind in ("object_center", "object_corner"):
            o = placed_objects.get(pt["object_name"])
            if o is None:
                world_err = 999.0
                note = "missing object"
            else:
                lo, hi = _world_aabb(o)
                actual = 0.5 * (lo + hi) if kind == "object_center" else hi
                actual_world = list(actual)
                world_err = (actual - expected).length

        elif kind == "copy_instance":
            samples = copy_samples.get(pt["object_name"], [])
            # Match index from label "...[k]"
            idx_s = pt["label"].rsplit("[", 1)[-1].rstrip("]")
            idx = int(idx_s) if idx_s.isdigit() else 0
            if idx >= len(samples):
                world_err = 999.0
                note = "missing copy sample"
            else:
                actual = samples[idx].matrix_world.translation
                actual_world = list(actual)
                world_err = (actual - expected).length

        elif kind == "frustum_probe":
            actual_world = list(expected)
            world_err = 0.0

        # Screen projection check for every point in front of camera
        rs = pt.get("rendom_screen")
        actual_screen: dict[str, float] | None = None
        if rs is not None:
            ndc = world_to_camera_view(scene, cam_obj, expected)
            bx = float(ndc.x)
            by = float(1.0 - ndc.y)
            bz = float(ndc.z)
            actual_screen = {"sx": bx, "sy": by, "depth": bz}
            uv_err = max(abs(bx - float(rs["sx"])), abs(by - float(rs["sy"])))

        ok = (world_err <= tol_m) and (uv_err <= tol_uv) and (note == "")
        if not ok:
            failed += 1
        max_world_err = max(max_world_err, world_err)
        max_uv_err = max(max_uv_err, uv_err)
        results.append({
            "id": pt["id"],
            "kind": kind,
            "label": pt["label"],
            "ok": ok,
            "world_err_m": world_err,
            "uv_err": uv_err,
            "actual_world": actual_world,
            "actual_screen": actual_screen,
            "note": note,
        })

    return {
        "ok": failed == 0,
        "total": len(results),
        "passed": len(results) - failed,
        "failed": failed,
        "max_world_err_m": max_world_err,
        "max_uv_err": max_uv_err,
        "tol_m": tol_m,
        "tol_uv": tol_uv,
        "points": results,
    }


def main() -> int:
    args = _parse_args()
    export_dir = Path(args.export).resolve()
    out_blend = Path(args.out).resolve()
    data = json.loads((export_dir / "scene_export.json").read_text(encoding="utf-8"))

    _clear_scene()
    scene = bpy.context.scene
    frames = data["frames"]
    frame_nums = [int(f["frame"]) for f in frames]
    active_frame = args.frame if args.frame is not None else frame_nums[0]
    scene.frame_start = min(frame_nums)
    scene.frame_end = max(frame_nums)
    scene.frame_set(active_frame)

    _configure_render_settings(scene, data, args.engine, args.mode)
    mats, tone_meta = _build_materials(export_dir, data, args.engine, args.mode)
    _build_compositor(scene, data, tone_meta, args.engine, args.mode)
    _build_world(scene, frames[0], args.mode)
    cam_obj = _build_camera(scene, frames)
    lights = _build_lights(scene, frames)
    placed_objects, copy_samples = _build_objects(scene, export_dir, data, mats, active_frame)

    scene.frame_set(active_frame)
    bpy.context.view_layer.update()

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))

    verify_report: dict[str, Any] | None = None
    if args.verify_out:
        verify_report = _verify_scene(
            scene,
            cam_obj,
            lights,
            placed_objects,
            copy_samples,
            data,
            args.tol_m,
            args.tol_uv,
        )
        vpath = Path(args.verify_out).resolve()
        vpath.parent.mkdir(parents=True, exist_ok=True)
        vpath.write_text(json.dumps(verify_report, indent=2), encoding="utf-8")

    summary = {
        "ok": True if verify_report is None else verify_report["ok"],
        "blend": str(out_blend),
        "engine": scene.render.engine,
        "mode": args.mode,
        "objects": len(placed_objects),
        "lights": len(lights),
        "materials": len(mats),
        "verify_passed": None if verify_report is None else verify_report["passed"],
        "verify_total": None if verify_report is None else verify_report["total"],
        "max_world_err_m": None if verify_report is None else verify_report["max_world_err_m"],
        "max_uv_err": None if verify_report is None else verify_report["max_uv_err"],
    }
    print("COMPARE_BLENDER_RESULT=" + json.dumps(summary))
    if verify_report is not None and not verify_report["ok"]:
        for pt in verify_report["points"]:
            if not pt["ok"]:
                print(
                    f"VERIFY_FAIL id={pt['id']} label={pt['label']} kind={pt['kind']} "
                    f"world_err={pt['world_err_m']:.6f} uv_err={pt['uv_err']:.6f} note={pt['note']}"
                )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
