# Towers, Rocks, Arches by Name

Build a shape by name (`round_tower`, `rock`, `arch`, `column`, `dome`), then bake solid forms to 3D models with `rendom bake form`.

Every hard edge needs a bevel in the form, as a strip on the mesh, or in the normal map. Razor edges catch no light and look like plastic.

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

Solid forms belong baked to models (`rendom bake form crag --cell 0.02`, or `--frames` if moving; `rendom guide meshes`); keep a live distance function only when measured faster or for forms that flow. Motions, looks and `seen` work as for a box (`rendom guide motions`); simulation and contacts use its box.

Custom shape in `film.shapes` (`{"name": "bell", "about": "a bell", "file": "bell.slang", "values": [..]}`): `float bell(float3 place, BellIn my)` receives metres from box middle, `my.size`, `my.seed`, and values, returning metres to surface (`< 0` inside, never overestimating; see `#include "rendom/kit/parts.slang"`). Declare `"layers": ["sheet"]` to sample `.exr` data via `my.sheet.at(uv).x` with object `"layers": {"sheet": {"file": .., "digest": ..}}`.

## Picture

Run `rendom guide shapes --picture` to write `shapes.png` from the example above (a pointed rock with large faces).

## Usual mistake

- Answering too much in a shape of your own, by stretching or bending `place`: holes appear. Divide the answer by the stretch.
