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
Hold hands or couple two bones across two skinned rigs over a time range with `rendom scene ik link NAME a=OBJ_A:hand_L b=OBJ_B:hand_R from=364f to=420f pull=0.75 --by anna` (`links` in `scene.json`; pull propagates through both shoulders and removes cleanly with `rendom scene ik unlink NAME --by anna`).
Retargeting shares clips across rigs of different proportions and bone counts: build a chain map with `rendom retarget map SRC.glb TGT.glb --out map.json` (optional `--override FILE`; lists unmapped bones), bake a `.glb` with `rendom retarget clip SRC.glb CLIP --to TGT.glb --map map.json --out OUT.glb --fps 24`, or play live with `rendom scene retarget set OBJ from=SRC.glb clip=CLIP map=map.json --by anna` (`fast` and `final`, zero shader recompiles; inspect with `show`, clear with `rm`).

For an in-place walk, `{"ik":{"source_velocity":[0,0.9]}}` restores ground travel in engine XY metres per second. It scales horizontal travel by leg length and vertical travel by hip height. The lock holds each plant and fits the pelvis to the soles and recorded knees. Use `"plant_lock":false` for floor clearance alone or `"feet":false` for the copied pose. `"leg_reach":1.0` allows full extension and is the default for older maps.

Clip metrics report source plants, knee error and steps in degrees, ankle and toe drift, sole gaps, pelvis offsets and speed changes, and unreachable frames. Frame indices start at zero. Set `"foot_pitch_degrees":[null,0]` in `ik` to estimate the left pitch from the plants and keep the copied right pitch. Apply artistic pose or travel edits before solving the lock.

Set `"toe_bend_max_degrees":0` for a stiff boot. The toe stays at bind relative to the foot, including with `"feet":false`. A flexible shoe uses `[30,8]` degrees up and down by default, with a soft limit. The source plants set its neutral toe angle. Stiff boots roll around the heel or forefoot edge and hold the toe through the opposite heel strike. Set `"planted_side_roll"` from 0 (level, the default) to 1 (all recorded side roll). The clip reports the largest sole angle and step when both pads can be measured.

Set `"leg_gap_mm":5` in the IK override to make room for the target boots and shins. The foot holds its shifted patch through heel and toe support, then blends through swing. Use 0 for the original foot solve.

## Joint positions

`rendom retarget joints motion.json --to actor.glb --out actor_motion.glb --person 0 --lock-feet` adds a clip named `joints`. Use `--name` to choose another unused name. Keep the same instance scale in the scene as in the table when positioning the baked actor.

Convert world-space position arrays to a joint table. Positions and ground heights are in metres with Z up, and times are seconds from the clip origin. `parents` uses zero-based indices, with the pelvis or movement root first. Put a joint's main direction child before its other children.

```python
import json

# names and parents describe the columns of positions, in parent-first order.
# positions has shape [person, sample, joint, xyz].
table = {
    "names": names, "parents": parents, "times": times.tolist(),
    "people": [{"positions": person.tolist()} for person in positions],
}
with open("motion.json", "w", encoding="utf-8") as file:
    json.dump(table, file)
```

By default, observation names match target bone names. A `--map` JSON file may contain `"bones":{"hip":"pelvis","duplicate":null}`, where `null` skips a column. For a gaze or hand aim, add a child point in the table and declare it in `"markers":{"gaze_tip":{"bone":"head","offset":[0,0.2,0]}}`. The offset is measured in the target bone's local coordinates.

- Set `people[N].scale` to source height divided by target stature for different-sized actors. The GLB keeps the bind lengths, and the scene instance supplies the uniform scale.
- To drive a separate motion root, give `people[N].root` one `[x,y,z,yaw]` row per time. Yaw is in radians about +Z. Set `"root":"root"` in the map to name the target node above the first mapped bone.
- Unmapped bones take their bind rotation. With `"pose":{"clip":"grip","time":0}` in the map, they take rotations from the named clip sample. This can carry a hand pose into the new clip.
- Optional `"limbs":[["upper_arm_L","forearm_L","hand_L"]]` in the table fits an end joint to its recorded position, using the middle joint as a bend guide. The three observations must map to consecutive target bones.
- To detect plants, add `"feet":[{"chain":["thigh_L","shin_L","foot_L"],"contact":"toe_L","contact_height":0.03}]` to the table. The chain names refer to observations mapped to consecutive target bones. `contact_height` is the source contact point's height above its sole. A contact mapped to the ankle's toe child pins the ball and lets the heel lift. Optional `people[N].ground` has one row per sample and one height per foot, in foot-list order. It defaults to zero.
- Pass `--ground SCENE.json` (with optional `--ground-object st_st` and `--ground-align` for tilted stairs in a gravity-space table) to query real tread and floor heights from the scene: soles never dip below a tread, landing drops are absorbed by knee and hip, and weight-bearing ground slides are turned into lifted steps (shift weight, lift heel, place).
- `--fps` adds interpolated keys while retaining the source sample instants. Error metrics use the source instants and report the mean and worst error over mapped joints, the worst horizontal contact movement between consecutive fully planted samples, the worst vertical sole miss and penetration, and any converted slide steps. Jump frames are zero-based source rows where an error vector changes faster than 2.4 m/s.

## Picture

Run `rendom guide meshes --picture` to write `meshes.png` from the example above (a crystal of 18 triangles with its shadow).

## Usual mistake

- A new file under the old name (`mesh.digest`): the scene names the content. The error says the command that takes the new one.
