# Meshes from Files

Place a 3D model (`.glb` or `.gltf`) into the scene; solid forms belong as models, imported or baked once with `rendom bake form`.

## Example

```text crystal.gltf
{"asset":{"version":"2.0"},"nodes":[{"name":"Crystal","mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],"materials":[{"name":"Quartz","pbrMetallicRoughness":{"baseColorFactor":[0.25,0.45,0.6,1],"roughnessFactor":0.2,"metallicFactor":0}}],"accessors":[{"bufferView":0,"componentType":5126,"count":13,"type":"VEC3","min":[-0.45,0,-0.39],"max":[0.45,2,0.39]},{"bufferView":1,"componentType":5121,"count":54,"type":"SCALAR"}],"bufferViews":[{"buffer":0,"byteLength":156},{"buffer":0,"byteOffset":156,"byteLength":54}],"buffers":[{"byteLength":210,"uri":"data:application/octet-stream;base64,AAAAAAAAAEAAAAAAZmbmPs3MrD8AAAAAZmZmPs3MrD8Ursc+ZmZmvs3MrD8Ursc+Zmbmvs3MrD8AAAAAZmZmvs3MrD8Urse+ZmZmPs3MrD8Urse+mpmZPgAAAAAAAAAAmpkZPgAAAAC4HoU+mpkZvgAAAAC4HoU+mpmZvgAAAAAAAAAAmpkZvgAAAAC4HoW+mpkZPgAAAAC4HoW+AAIBAQIIAQgHAAMCAgMJAgkIAAQDAwQKAwoJAAUEBAULBAsKAAYFBQYMBQwLAAEGBgEHBgcM"}]}
```

```sh gpu
rendom scene new --name meshes_demo --by anna
rendom scene mesh add crystal crystal.gltf height=2 on=ground yaw=20 --by anna
rendom scene set s1.camera "{}" s1.camera.eye_z 1.4 s1.camera.vfov 30 s1.camera.want.crystal.height 60 --by anna
rendom frame --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- File: `.glb` or `.gltf`; from elsewhere it is copied into `meshes/`. `rendom scene mesh show FILE` names parts, colours, size and what is not drawn.
- `height`, `width` or `depth`: metres of one side; the other two follow. Without it the size of the file counts.
- `look`: without it the thing has the colours and pictures of its file; with it that look replaces all of them.
- `build.parts`: `{"leaves": "leaf"}` gives one part its own look, by the name of a node or a material.
- `looks.mesh_colours`: of the kind `material.mesh`; its `tint`, `roughness`, `glow` and `snow` change the colours of all files.

Up and front of the file turn to match the scene. Repeat one mesh via `models` + `copies` (`rendom guide tables`); triangles are stored once. Custom shaders (`rendom guide shaders`) start with `meshSurface(hit)` and `meshUv(hit).at`. Alpha-cutout leaves work near and far. Per-frame mesh films need `asset.extras.rendom.ticks`. Skeleton clips play on GPU; optional tracks `<object>.pace`, `phase` (cycles), `time` (s), and `clip` drive each instance independently. Shape keys and non-skeleton animations stay at rest.

Runtime IK (`build.ik`: `two_bone`, `fabrik`, `look_at`; `rendom scene ik`) solves in world or local space with zero shader recompiles; animate via `rendom scene ik pin` or tracks `<object>.ik.<name>.{x,y,z,weight,pole.x,pole.y,pole.z}`. Retarget clips across rigs with `rendom retarget map SRC.glb TGT.glb --out map.json` (optional `--override FILE`), bake with `rendom retarget clip SRC.glb CLIP --to TGT.glb --map map.json --out OUT.glb --fps 24`, or play live with `rendom scene retarget set OBJ from=SRC.glb clip=CLIP map=map.json --by anna` (`show`, `rm`).

Override `ik` options: `source_velocity` (`[x,y]` m/s restores in-place travel scaled by leg/hip), `plant_lock` (`false` for floor clearance only), `feet` (`false` for copied pose), `leg_reach` (`1.0` default), `foot_pitch_degrees` (`[null,0]` estimates left, keeps right), `toe_bend_max_degrees` (`0` stiff boot, `[30,8]` default flexible shoe), `planted_side_roll` (`0` level default to `1`), and `leg_gap_mm` (`5` clears boots/shins, `0` original solve). Metrics report plants, knee error, ankle/toe drift, sole gaps, pelvis offset, and unreachable frames (zero-based).

From world-space joint tables: `rendom guide joints`. Choosing a model path: `rendom guide making`.

## Picture

Run `rendom guide meshes --picture` to write `meshes.png` from the example above (a crystal of 18 triangles with its shadow).

## Usual mistake

- A new file under the old name (`mesh.digest`): the scene names the content. The error says the command that takes the new one.
