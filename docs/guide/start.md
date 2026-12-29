# Start

Create `scene.json` in the current folder, build a sunlit sandstone arch beside a spruce, and draw one checked still.

## Example

```text look.txt
set frame [1920,1080]
set looks.stone.kind material.honey looks.floor.kind material.plain looks.floor.values.colour [0.46,0.36,0.25] looks.floor.values.roughness 0.92 ground.look floor
set looks.sun.kind light.key looks.sun.values.direction [-0.88,0.32,0.22] looks.sun.values.colour [1,0.64,0.30] looks.sun.values.strength 3.8
set looks.sky.kind light.sky looks.sky.values.low [0.98,0.72,0.44] looks.sky.values.high [0.20,0.38,0.70] looks.sky.values.fill [0.16,0.18,0.24]
add keep class=tower size=[11,4.5,16] on=ground build.kind=field build.shape=arch look=stone
set s1.camera.0.pos [8,-34,4.8] s1.camera.0.target [1.5,0,8.2] s1.camera.0.vfov 38
```

```sh gpu
rendom scene new --name demo --by anna
rendom model tree --kind spruce --seed 7 --height 11 --out meshes/spruce.glb
rendom scene apply look.txt --by anna
rendom scene mesh add tree meshes/spruce.glb height=11 at=[8.5,2,5.5] hangs=root --by anna
rendom frame --scene scene.json --at 0f --out out/still.png
```

```json expect
{"ok": true, "command": "frame", "data": {"file": "out/still.png", "frame": 0, "tick": 0, "size": [960, 540], "samples": 32, "check": {"verdict": "pass"}}, "next": []}
```

## Five values

- `--by NAME`: author name saved on every revision; keep one name so `rendom scene undo` reverts your edits.
- `scene new` & `size`: `scene new` already creates `ground`, `sun`, and `earth`; sizes are `[right, away from the camera, up]` metres.
- `--at TIME`: frame (`0f`, zero-based) or bare seconds (`1.5`, no `s`); named moments live in `rendom guide time`.
- `--quality NAME` (default `draft`): `clay`, `fast` (realtime), `draft` (half size), `look`, `final` (full `frame` size).
- `--out FILE` (default `out/f_NNNNN.png`): PNG written only after checks pass; pick a new name to compare edits.

Solid things are 3D models (`rendom guide making`, `rendom guide meshes`); keep `film.distance` only where measured faster or for flowing forms, else bake (`rendom bake form`). `rendom doctor` touches the graphics card; a cold first render takes about 15 s (`compiling shaders done/total` on stderr every 3 s), scene switches take about a second, and per-card driver caches stay on disk.

Inspect what exists with `rendom scene show`. Next: `rendom guide style` (a shot in our style from an empty folder to a clip), `rendom help frame`, `rendom guide changing`, `rendom guide materials`, `rendom guide rendering`.

## Picture

Run `rendom guide start --picture` to write `start.png` from the example above (a sunlit sandstone arch beside a spruce in evening light).

## Usual mistake

- Passing `--at 1.5s` (`clock.bad_time`) or naming an undefined look (`look.not_described`): use bare seconds (`1.5`) and set `looks.<name>.kind` first.
