# Towers, Rocks, Arches by Name

Set a whole shape as one object, without a shader: `round_tower`, `rock`, `arch`, `column`, `dome`. Move it, turn it, give it other values.

## Example

```sh gpu
rendom scene new --name shapes_demo --by anna
rendom scene add crag class=free size=[2,2,3] size_reason=demo on=ground build.kind=field build.shape=rock --by anna
rendom scene set crag.build.set.sharp 0.8 crag.build.seed 4 --by anna
rendom scene set s1.camera "{}" s1.camera.eye_z 1.6 s1.camera.vfov 30 s1.camera.want.crag.height 60 --by anna
rendom frame --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `build.shape`: the name. `rendom guide list shapes` shows all, `rendom guide list shapes rock` the values of one with range and default.
- `build.set`: values by name, `{"sharp": 0.8, "faces": 7}`; what is not named has its default.
- `size`: metres of its box. A `rock` in a cube is a boulder, in a wide box a cliff, in a high one a needle.
- `build.seed`: another rock of the same kind.
- `tracks`: `"crag.sharp": [{"at": 0, "value": 0.2}, {"at": 2, "value": 0.8}]` moves the value while the film runs.

Motions, looks and `seen` work as for a solid box: `rendom guide motions`. Simulation, contacts and things that lie on it take its box, not its shape. As triangles, which cost next to nothing in a frame: `rendom bake form crag --cell 0.02`.

A shape of your own, in the scene: `"film": {"shapes": [{"name": "bell", "about": "a bell", "file": "bell.slang", "values": [..]}]}`. The file holds `float bell(float3 place, BellIn my)`: `place` in metres from the middle of the box, `my.size`, `my.seed`, and each value by name. It answers metres to the surface, below 0 inside, and never more than the truth; `#include "rendom/kit/parts.slang"` has parts that keep to that. It may read numbers from an `.exr`: declare `"layers": ["sheet"]`, write `my.sheet.at(uv).x`, and give the object `"layers": {"sheet": {"file": .., "digest": ..}}`.

## Picture

Run `rendom guide shapes --picture` to write `shapes.png` from the example above (a pointed rock with large faces).

## Usual mistake

- Answering too much in a shape of your own, by stretching or bending `place`: holes appear. Divide the answer by the stretch.
