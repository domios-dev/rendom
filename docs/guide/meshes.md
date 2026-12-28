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

Up and front of the file are turned to those of the scene. Many of one kind are copies: write the mesh as the only thing of one of `models`, and an object of `copies` that names it (`rendom guide tables`); its triangles are stored once. A shader of yours (`rendom guide shaders`) starts from the file with `Surface s = meshSurface(hit);` and finds its place in the pictures with `meshUv(hit).at`. Leaves cut out of cards by a picture work, near and far. A film of forms, one mesh for each moment, needs `asset.extras.rendom.ticks` in the file. Skeletons and their bone animations move on the card by time; optional tracks `<object>.pace`, `<object>.phase` (cycles), `<object>.time` (seconds) and `<object>.clip` drive each object independently without duplicating triangles. Shape keys and non-skeleton animations stay at rest.
Runtime IK (`build.ik`: `two_bone`, `fabrik`, `look_at`, managed with `rendom scene ik`) solves in world or local space across full and fast renderers with zero shader recompiles.
Animate IK targets, poles, and blend weights with `rendom scene ik pin` or spline tracks `<object>.ik.<name>.{x,y,z,weight,pole.x,pole.y,pole.z}`.
Retargeting shares clips across rigs of different proportions and bone counts: build a chain map with `rendom retarget map SRC.glb TGT.glb --out map.json` (optional `--override FILE`; lists unmapped bones), bake a `.glb` with `rendom retarget clip SRC.glb CLIP --to TGT.glb --map map.json --out OUT.glb --fps 24`, or play live with `rendom scene retarget set OBJ from=SRC.glb clip=CLIP map=map.json --by anna` (`fast` and `final`, zero shader recompiles; inspect with `show`, clear with `rm`).

For an in-place walk, an override such as `{"ik":{"source_velocity":[0,0.9]}}` restores ground travel in engine XY metres per second over one clip. Horizontal travel scales with mapped leg length. Vertical travel scales with hip height. The lock holds each plant near its target ankle and toe positions at contact, fits pelvis height to the supporting soles and the recorded knees, and applies a horizontal pelvis correction. Set `"plant_lock":false` for floor clearance alone or `"feet":false` for the copied pose. `"leg_reach":1.0` allows full extension and is the default for older maps.

Clip metrics include source plant intervals in seconds, knee error and knee steps in degrees, ankle and toe drift in the ground plane over each whole plant, pelvis height and horizontal correction in mm, and unreachable frame counts for each leg. Frame indices start at zero. The solver estimates one boot pitch correction per foot from the source plants. Set `"foot_pitch_degrees":[null,0]` in `ik` to estimate the left pitch and keep the copied right pitch. Clip metrics show the applied corrections, the largest ankle-to-toe turn and pitch step, and the 95th percentile and maximum change in horizontal pelvis velocity in mm per frame. Metrics also report planted sole gap and frames above 5 mm, pelvis height offset and step, vertical speed change and bob. Apply any artistic pose or travel edits before solving the lock.

Set `"toe_bend_max_degrees":0` for a stiff boot. The toe stays at bind relative to the foot, including with `"feet":false`. A flexible shoe uses `[30,8]` degrees up and down by default, with a soft limit. The source plants set its neutral toe angle. Stiff boots roll around the heel or forefoot edge in contact. A walking boot keeps toe support through the opposite heel strike and carries its toe-off turn into swing. Set `"planted_side_roll"` from 0 (level across, the default) to 1 (keep all recorded side roll in contact). The clip reports the largest sole angle and step from skinned heel and forefoot vertices, when both pads can be measured.

## Picture

Run `rendom guide meshes --picture` to write `meshes.png` from the example above (a crystal of 18 triangles with its shadow).

## Usual mistake

- A new file under the old name (`mesh.digest`): the scene names the content. The error says the command that takes the new one.
