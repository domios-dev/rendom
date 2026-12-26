# Cross-Engine Comparison Export (RENDOM / Blender / Unreal)

One exporter turns any RENDOM `scene.json` into a portable folder with relative paths shared by Blender (EEVEE & Cycles) and Unreal Engine 5.

## Layout

```text
<export_dir>/
  scene_export.json     # Full resolved scene: frames, camera, lights, models, objects, tones, 20 verify points
  tones.tsv             # Flat-tone table: source (measured|assumed), surface_mode, pattern_carrier, step colour/edge/share, outline colour/width
  verify_points.json    # 20 reference points (camera, lamps, objects, copies, frustum) in RENDOM m, screen UV, Unreal cm
  meshes/*.glb          # Copied .glb meshes, per-frame --frames splits, merged Build::Pieces, pattern-baked meshes, unit box/plane
  textures/*_pattern.png# Baked pattern PNGs for coarse pattern-painted meshes (also embedded in their .glb)
  instances/*.{json,tsv}# Build::Copies world transforms (variant, pos, turn, scale, lean, colour)
  unreal/
    README.md           # Step-by-step Unreal Engine 5 setup & flat-tone post-process guide
    actors.tsv          # Actors in UE centimetres & degrees
    camera.tsv          # Per-frame CineCameraActor poses & focal lengths
    lights.tsv          # Lights in Lux / Candelas & UE rotations
    tones.tsv           # Copy of flat-tone table
    verify_points.tsv   # 20 reference points in UE cm and RENDOM screen UV
    build_unreal.py     # Headless Unreal Editor Python builder (UE 5.4/5.5+)
```

## Commands

Export one frame or a frame range from any RENDOM scene:

```powershell
python -B tools/compare/export_scene.py --scene path/to/scene.json --out path/to/export --at 0f
python -B tools/compare/export_scene.py --scene path/to/scene.json --out path/to/export --frames 0..23
```

Measure real flat tones, light steps, outlines, and bake mesh patterns from a finished RENDOM multi-part `.exr` (`color`, `ids`, `depth`) on CPU (or pass `--from-render frame.exr` directly to `export_scene.py`):

```powershell
python -B tools/compare/measure_tones.py --export path/to/export --render path/to/frame.exr
```

- Looks measured from the render are marked `measured` in `tones.tsv` (with step colours, pixel shares, light-step edges, and outline colour/width); unseen looks remain marked `assumed`.
- Surfaces whose colours do not follow light steps (faces, layered ground, cuts) are classified `surface_mode = pattern`: dense meshes are baked into `COLOR_0` corner colours inside `meshes/<name>.glb`, coarse meshes (planes, boxes) are baked into `TEXCOORD_0` + `textures/<name>_pattern.png` (and embedded in the `.glb`) so RENDOM, Blender, and Unreal share identical data. Anything that cannot be carried over (unbaked `Build::Field` proxies, occluded/off-screen parts) is stated plainly in `tones.tsv` and `scene_export.json`.

Build a Blender `.blend` headless on CPU (no render, never touches user preferences) and verify all 20 points:

```powershell
blender --background --factory-startup --python tools/compare/build_blender.py -- `
    --export path/to/export --out path/to/scene_eevee.blend --engine eevee --mode flat --verify-out path/to/verify_eevee.json

blender --background --factory-startup --python tools/compare/build_blender.py -- `
    --export path/to/export --out path/to/scene_cycles.blend --engine cycles --mode flat --verify-out path/to/verify_cycles.json
```

Use `--mode pbr` for bounced lighting comparisons (`max_bounces = 2` in Cycles, raytracing enabled in EEVEE).

## Coordinate, Camera, and Light Conversions

- **RENDOM -> Blender:** Both are right-handed Z-up in metres (`+X` right, `+Y` forward, `+Z` up). glTF Y-up `(x, y, z)` maps to `(x, -z, y)` in both `rendom-mesh` and Blender's glTF importer.
  - Mesh placement matches `rendom-mesh`: `world(v) = (at - rot(yaw) * (mesh_center * scale)) + rot(yaw) * (v * scale)` with `scale = object.size / mesh_size`.
  - Camera: `sensor_fit = VERTICAL`, `sensor_height = 24 mm`, `lens = 24 / (2 * tan(vfov / 2))`, `shift_x = shift[0]`, `shift_y = shift[1]`, world basis columns `[right, up, -forward, pos]`.
- **RENDOM -> Unreal:** Unreal is left-handed Z-up in centimetres (`+X` forward, `+Y` right, `+Z` up).
  - `(x_ue, y_ue, z_ue) = (y_r * 100, x_r * 100, z_r * 100)`, `Yaw_ue = -yaw_r`, scale axes `(sy_r, sx_r, sz_r)`.
- **Lamps (from `rendom-look/slang/light.slang` where `surface_light = PI * f_r * cos(theta)`):**
  - `light.key` / `light.rim` -> Blender `SUN` `energy = PI * strength * peak` (`angle = radians(size)`); Unreal `DirectionalLight` `Intensity = PI * strength * peak` Lux (`SourceAngle = 0.5 * size`).
  - `light.small` -> Blender `POINT` `energy = 4 * PI^2 * strength * peak`; Unreal `PointLight` `Intensity = PI * strength * peak` Candelas.
  - `light.spot` -> Blender `SPOT` `energy = 4 * PI^2 * strength * peak * dist^2`; Unreal `SpotLight` `Intensity = PI * strength * peak * dist^2` Candelas.

## Flat Tones in Blender: EEVEE vs Cycles

- **EEVEE (`BLENDER_EEVEE_NEXT`):** Each non-shining material uses `Diffuse BSDF (white)` -> `ShaderNodeShaderToRGB` -> `RGB to BW` -> `ColorRamp (CONSTANT)` populated from `tones.tsv` -> `Emission`, with a Compositor outline pass (`IndexOB` + `Normal` Sobel darkened by `line_dark`).
- **Cycles (OptiX GPU):** `ShaderNodeShaderToRGB` does not exist in Cycles, and OSL toon shaders force CPU execution. Instead, Cycles flat mode keeps full **OptiX GPU** acceleration:
  1. Every non-shining material is a pure-white `Diffuse BSDF` with unique `material.pass_index` (`1..N`); shining materials use `Emission`.
  2. `max_bounces = 0` (`diffuse/glossy/transmission/volume = 0`), `use_persistent_data = True`, `use_adaptive_sampling = True`, `OPENIMAGEDENOISE`.
  3. The `DiffDir` pass carries exact OptiX raytraced direct light and shadows.
  4. The Compositor steps `RGBToBW(DiffDir)` through one `CompositorNodeValToRGB (CONSTANT)` per look, masks each look with `CompositorNodeIDMask(IndexMA)` over `Env + Emit`, and applies the same `IndexOB` + `Normal` outlines.

## Unreal Status

Unreal Engine is **not installed** on this machine (awaiting explicit owner approval and disk budget). Every exported folder already contains a complete, self-contained `unreal/` subfolder (`README.md`, `*.tsv`, and `build_unreal.py`) ready to run inside Unreal Editor 5.4/5.5+ as soon as Unreal is available.

## Tests

Pure-CPU test suite (exports a synthetic multi-feature scene and verifies both EEVEE and Cycles `.blend` builds in Blender `--background` with zero rendering):

```powershell
$env:RENDOM_BLENDER = "path/to/blender.exe"
python -B -m unittest discover -s tools/compare/tests -v
```

Or pass `--blender path/to/blender.exe` directly to `tools/compare/tests/test_compare.py`.
