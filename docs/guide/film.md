# Film Builder's Guide

Build a shot end to end: shared-skeleton character, baked set, moving part, flat scene-value look, live preview, and final render.

Every hard edge needs a bevel in the form, as a strip on the mesh, or in the normal map. Razor edges catch no light and look like plastic.

## Example

```slang flat.slang
import film;
import hit;
import names;
Surface film_surface(Hit hit, float pixel, FilmMoment moment) {
    Surface s = plainSurface(float3(0.0), 1.0, hit.normal);
    s.mirror = 0.0;
    s.chalk = 0.0;
    float rim = smoothstep(1.0 - filmValue(LOOK_RIM_WIDTH), 1.0, max(0.0, dot(hit.normal, normalize(float3(0.7, -0.3, 0.6)))));
    s.glow = lerp(filmValue3(LOOK_COLOUR), filmValue3(LOOK_RIM), rim);
    return s;
}
```

```text actor.gltf
{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,2]}],"nodes":[{"name":"root","children":[1]},{"name":"upper","translation":[0,0.7,0]},{"name":"hero","mesh":0,"skin":0}],"skins":[{"joints":[0,1],"inverseBindMatrices":5}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":3,"material":0},{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":4,"material":1}]}],"materials":[{"name":"coat"},{"name":"scarf"}],"animations":[{"name":"sway","samplers":[{"input":6,"output":7}],"channels":[{"sampler":0,"target":{"node":1,"path":"rotation"}}]}],"accessors":[{"bufferView":0,"byteOffset":0,"componentType":5126,"count":9,"type":"VEC3","min":[-0.34,0.0,-0.34],"max":[0.34,1.8,0.34]},{"bufferView":0,"byteOffset":108,"componentType":5121,"count":9,"type":"VEC4"},{"bufferView":0,"byteOffset":144,"componentType":5121,"count":9,"type":"VEC4","normalized":true},{"bufferView":0,"byteOffset":180,"componentType":5121,"count":30,"type":"SCALAR"},{"bufferView":0,"byteOffset":212,"componentType":5121,"count":18,"type":"SCALAR"},{"bufferView":0,"byteOffset":232,"componentType":5126,"count":2,"type":"MAT4"},{"bufferView":0,"byteOffset":360,"componentType":5126,"count":3,"type":"SCALAR","min":[0.0],"max":[1.0]},{"bufferView":0,"byteOffset":372,"componentType":5126,"count":3,"type":"VEC4"}],"bufferViews":[{"buffer":0,"byteLength":420}],"buffers":[{"byteLength":420,"uri":"data:application/octet-stream;base64,exSuvgAAAAB7FK6+exSuPgAAAAB7FK6+exSuPgAAAAB7FK4+exSuvgAAAAB7FK4+rkdhvgAAoD+uR2G+rkdhPgAAoD+uR2G+rkdhPgAAoD+uR2E+rkdhvgAAoD+uR2E+AAAAAGZm5j8AAAAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAAAAEAAAABAAAAAQAA/wAAAP8AAAD/AAAA/wAAAEC/AABAvwAAQL8AAEC/AAAA/wAAAAEFAAUEAQIGAQYFAgMHAgcGAwAEAwQHAAMCAAIBAAAEBQgFBggGBwgHBAgEBwYEBgUAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAgD8AAIA/AAAAAAAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAMzMzvwAAAAAAAIA/AAAAAAAAAD8AAIA/AAAAAAAAAABlgw6+NYJ9PwAAAAAAAAAAZYMOPjWCfT8AAAAAAAAAAGWDDr41gn0/"}]}
```

```text shot.txt
set looks.coat.kind material.film looks.coat.surface flat.slang looks.coat.values.colour [0.12,0.22,0.48] looks.coat.values.rim [0.95,0.58,0.18] looks.coat.values.rim_width 0.35
set looks.scarf.kind material.film looks.scarf.surface flat.slang looks.scarf.values.colour [0.85,0.14,0.12] looks.scarf.values.rim [1,0.78,0.4] looks.scarf.values.rim_width 0.25
set hero.class person hero.build.parts {"coat":"coat","scarf":"scarf"} tracks.hero.pace [{"at":0,"value":1}] tracks.hero.phase [{"at":0,"value":0.25}]
add set_rock class=rock size=[1.4,1.4,2.2] on=ground behind=hero gap=1.0 build.kind=field build.shape=rock
add prop class=furniture size=[0.4,0.4,0.5] on=ground left_of=hero gap=0.25 look=scarf
set s1.camera {} s1.camera.eye_z 1.4 s1.camera.vfov 34 s1.camera.want.hero.height 42
```

```sh
rendom scene new --name hero_shot --by anna
rendom scene mesh add hero actor.gltf height=1.8 on=ground --by anna
rendom scene apply shot.txt --by anna
rendom bake form set_rock --for scene.json --cell 0.12 --out meshes/set_rock.glb
rendom scene motion add prop arrival land=0.5 flight=0.4 from=[6,0,2] --by anna
```

```sh gpu
rendom render final --range 12f..14f --out out
```

```json expect
{"ok": true, "command": "render final", "data": {"dry_run": false, "progress": {"done": 2}}}
```

## Five values

- Character: `build.kind` `"mesh"` on a `.glb` skin; assign `build.parts` slots and drive `tracks.<name>.pace` and `phase` (`time`, `clip`) per actor.
- Set: place static `.glb` models with `rendom scene mesh add`, or bake a distance form via `rendom bake form NAME --for scene.json`.
- Moving part: attach rigid operators (`rendom scene motion add`) or scalar tracks; bake deforming forms with `rendom bake form NAME --frames 0..48`.
- Flat hero look: share one `material.film` shader; keep `colour`, `rim`, `rim_width` in `looks.<name>.values` so colour edits compile zero shaders.
- Preview loop: `rendom play --quality draft` plays 24 fps live; `rendom serve --quality final` redraws still edits in < 0.3 s.

Reuse one rigged `.glb` across actors with distinct `build.parts` looks and `pace`/`phase` tracks without duplicating triangles. After `rendom bake form`, replace the field with the returned `build`, `size`, and `at`; multi-frame `--frames` meshes load only the frames requested.

In `rendom serve --quality final`, write JSON lines like `{"at":"12f","out":"out/edit.png"}` to stdin after saving edits (meshes and shaders stay in VRAM; send `{"quit":true}` or EOF to exit). Finish sequences with `rendom render final --range 0f..48f --out out/final`, verify with `rendom film check`, and encode with `rendom export clip`. More: `rendom guide meshes`, `rendom guide shaders`, `rendom guide motions`, `rendom guide looking`, `rendom guide rendering`.

## Picture

Run `rendom guide film --picture` to write `film.png` from the example above (the flat-shaded skinned hero with baked set and moving prop).

## Usual mistake

- Hardcoding colours in Slang or leaving solid fields unbaked: put colours in `looks.<name>.values` (zero recompile) and bake solid forms once.
