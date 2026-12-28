# Recipe: A Person Walks Through a Scene

He says "have a person walk across the floor" — place a rigged actor, move them across the scene, and check a contact strip.

## Example

```text actor.gltf
{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,2]}],"nodes":[{"name":"root","children":[1]},{"name":"upper","translation":[0,0.7,0]},{"name":"hero","mesh":0,"skin":0}],"skins":[{"joints":[0,1],"inverseBindMatrices":5}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":3,"material":0},{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":4,"material":1}]}],"materials":[{"name":"coat"},{"name":"scarf"}],"animations":[{"name":"sway","samplers":[{"input":6,"output":7}],"channels":[{"sampler":0,"target":{"node":1,"path":"rotation"}}]}],"accessors":[{"bufferView":0,"byteOffset":0,"componentType":5126,"count":9,"type":"VEC3","min":[-0.34,0.0,-0.34],"max":[0.34,1.8,0.34]},{"bufferView":0,"byteOffset":108,"componentType":5121,"count":9,"type":"VEC4"},{"bufferView":0,"byteOffset":144,"componentType":5121,"count":9,"type":"VEC4","normalized":true},{"bufferView":0,"byteOffset":180,"componentType":5121,"count":30,"type":"SCALAR"},{"bufferView":0,"byteOffset":212,"componentType":5121,"count":18,"type":"SCALAR"},{"bufferView":0,"byteOffset":232,"componentType":5126,"count":2,"type":"MAT4"},{"bufferView":0,"byteOffset":360,"componentType":5126,"count":3,"type":"SCALAR","min":[0.0],"max":[1.0]},{"bufferView":0,"byteOffset":372,"componentType":5126,"count":3,"type":"VEC4"}],"bufferViews":[{"buffer":0,"byteLength":420}],"buffers":[{"byteLength":420,"uri":"data:application/octet-stream;base64,exSuvgAAAAB7FK6+exSuPgAAAAB7FK6+exSuPgAAAAB7FK4+exSuvgAAAAB7FK4+rkdhvgAAoD+uR2G+rkdhPgAAoD+uR2G+rkdhPgAAoD+uR2E+rkdhvgAAoD+uR2E+AAAAAGZm5j8AAAAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAA/wAAAP8AAAD/AAAA/wAAAEC/AABAvwAAQL8AAEC/AAAA/wAAAAEFAAUEAQIGAQYFAgMHAgcGAwAEAwQHAAMCAAIBAAAEBQgFBggGBwgHBAgEBwYEBgUAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAgD8AAIA/AAAAAAAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAMzMzvwAAAAAAAIA/AAAAAAAAAD8AAIA/AAAAAAAAAABlgw6+NYJ9PwAAAAAAAAAAZYMOPjWCfT8AAAAAAAAAAGWDDr41gn0/"}]}
```

```sh gpu
rendom scene new --name walk_demo --by anna
rendom scene mesh add hero actor.gltf height=1.8 on=ground --by anna
rendom scene motion add hero slide at=0 duration=1.5 offset=[-2.4,0,0] --by anna
rendom scene set s1.camera "{}" s1.camera.eye_z 1.4 s1.camera.vfov 34 s1.camera.want.hero.height 55 --by anna
rendom sheet --at 0,0.75,1.5 --out out/walk.png
```

```json expect
{"ok": true, "command": "sheet", "data": {"file": "out/walk.png"}}
```

## Five values

- "Put a rigged person in": `rendom scene mesh add hero actor.glb height=1.8 on=ground --by anna` (`rendom guide meshes`).
- "Move them across the floor": `rendom scene motion add hero slide at=0 duration=1.5 offset=[-2.4,0,0]` (`rendom guide motions`).
- "Tune stride timing": drive `tracks.hero.pace`, `tracks.hero.phase`, `tracks.hero.time`, or `tracks.hero.clip` per actor.
- "Transfer another rig's walk": `rendom retarget map` + `rendom retarget clip`, or `rendom retarget joints` from joint positions (`rendom guide joints`).
- "Check the walk": `rendom sheet --at 0,0.75,1.5` for a contact strip, or `rendom play` for 24 fps live playback.

## Picture

Run `rendom guide walk --picture` to write `walk.png` from the example above (three frames of the rigged actor crossing the floor).

## Usual mistake

- Setting both `on=ground` and `at` on the actor (`place.twice`): pick one, or nudge with `aside` and `lift`.
