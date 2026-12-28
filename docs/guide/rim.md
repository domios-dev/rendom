# Pixel Rim Line on Models

Draw a thin pixel-width rim line inside a mesh's lit silhouette across Fast, Look, and Final.

## Example

```text crystal.gltf
{"asset":{"version":"2.0"},"nodes":[{"name":"Crystal","mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],"materials":[{"name":"Quartz","pbrMetallicRoughness":{"baseColorFactor":[0.25,0.45,0.6,1],"roughnessFactor":0.2,"metallicFactor":0}}],"accessors":[{"bufferView":0,"componentType":5126,"count":13,"type":"VEC3","min":[-0.45,0,-0.39],"max":[0.45,2,0.39]},{"bufferView":1,"componentType":5121,"count":54,"type":"SCALAR"}],"bufferViews":[{"buffer":0,"byteLength":156},{"buffer":0,"byteOffset":156,"byteLength":54}],"buffers":[{"byteLength":210,"uri":"data:application/octet-stream;base64,AAAAAAAAAEAAAAAAZmbmPs3MrD8AAAAAZmZmPs3MrD8Ursc+ZmZmvs3MrD8Ursc+Zmbmvs3MrD8AAAAAZmZmvs3MrD8Urse+ZmZmPs3MrD8Urse+mpmZPgAAAAAAAAAAmpkZPgAAAAC4HoU+mpkZvgAAAAC4HoU+mpkZvgAAAAAAAAAAmpkZvgAAAAC4HoW+mpkZPgAAAAC4HoW+AAIBAQIIAQgHAAMCAgMJAgkIAAQDAwQKAwoJAAUEBAULBAsKAAYFBQYMBQwLAAEGBgEHBgcM"}]}
```

```text rim.txt
set looks.body.kind material.plain looks.body.values.colour [0,0,0] looks.body.values.mirror 0 looks.body.values.chalk 0 looks.body.values.rim_receiver 1
set looks.rim.kind light.rim looks.rim.values.colour [2.15,0.92,0.15] looks.rim.values.strength 1 looks.rim.values.draw 0
set looks.rim.values.screen_width 1.5 looks.rim.values.screen_falloff 0.72 looks.rim.values.screen_aim 1 looks.rim.values.screen_depth_gap 0.42 looks.rim.values.screen_marked 1 looks.rim.values.aim [0.28,3.8,1.9]
set s1.camera {} s1.camera.eye_z 1.2 s1.camera.vfov 30 s1.camera.want.crystal.height 55
```

```sh gpu
rendom scene new --name rim_demo --by anna
rendom scene mesh add crystal crystal.gltf height=2 on=ground --by anna
rendom scene apply rim.txt --by anna
rendom scene set crystal.look body --by anna
rendom frame --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `looks.rim.values.screen_width` (default `0` px): width in output pixels measured inward from a mesh's lit silhouette; `0` turns it off.
- `looks.rim.values.screen_falloff` (default `0`): `0`–`1` tapers the line as the silhouette turns away from the light.
- `looks.rim.values.screen_aim` (default `0`): `0`–`1` aims the lit side toward `aim` instead of far `direction`.
- `looks.rim.values.screen_depth_gap` (default `0` m): minimum depth behind the silhouette so touching pairs stay clean.
- `looks.rim.values.screen_marked` & `screen_light` (defaults `0`): limit to `rim_receiver: 1` parts; `screen_light` (`0`–`1`) scales rim by shadowed light.

For near-black rimmed figures across Fast, Look, and Final, set `colour: [0,0,0]`, `mirror: 0`, `chalk: 0`, and `rim_receiver: 1` on their material, with `draw: 0` on `light.rim`. This mode takes one sample across the picture each round. Key and curved-edge rims: `rendom guide lights`. All knobs: `rendom guide list materials rim`.

## Picture

Run `rendom guide rim --picture` to write `rim.png` from the example above (a near-black crystal outlined by a warm pixel rim line).

## Usual mistake

- Enabling `screen_marked` without setting `rim_receiver: 1` on the mesh's `material.plain` look, leaving no pixel rim drawn.
