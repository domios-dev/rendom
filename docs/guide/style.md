# Shot in Our Style

Take a shot in our style from an empty folder to a clip in ten steps — clear silhouettes, light in planes, wind, fog, and gouache.

## Example

```text land.land.json
{"schema":"rendom.land/1","seed":19,"size":[180,180],"grid":96,"wind_degrees":18,"focus":[{"at":[0,15],"radius":45,"cell":2}],"lod":{"min_cell":2,"max_cell":12,"tile_cells":8},"rings":[{"name":"land","radius":140,"texture_size":128}],"layers":[{"kind":"base","form":"dunes","height":14,"wavelength":70,"style":"mixed","slip_degrees":33},{"kind":"flatten","at":[0,12],"size":[14,14],"height":8,"falloff":8}],"material":{"preset":"dunes"}}
```

```text shot.txt
set looks.accent.kind material.plain looks.accent.values.colour [0.88,0.20,0.12]
set looks.sun.kind light.key looks.sun.values.direction [-0.92,0.28,0.16] looks.sun.values.colour [1,0.48,0.12] looks.sun.values.strength 3.8
set looks.fog.kind air.fog looks.fog.values.dense 0.004 looks.fog.values.height 8 looks.fog.values.haze 0.002
set film.picture gouache film.picture_values.line 0.7 film.picture_values.grain 0.5
set wind {"direction":12,"speed":12,"gust_strength":0.8}
add traveller class=person size=[0.6,0.5,1.75] at=[0,12,8.56] hangs=air look=accent
set terrain.into ["traveller"] s1.camera.0.pos [0,-14,12.5] s1.camera.0.target [0,36,8] s1.camera.0.vfov 34
```

```sh gpu
rendom scene new --name evening_shot --by anna
rendom model land land.land.json --out meshes/dunes.glb --no-gpu
rendom scene mesh add terrain meshes/dunes.glb width=180 class=free size_reason="dunes" on=ground --by anna
rendom scene apply shot.txt --by anna
rendom render fast --scene scene.json --range 0f..4f --out out --video out/clip.mp4
```

```json expect
{"ok": true, "command": "render fast", "data": {"dry_run": false, "video": "out/clip.mp4"}}
```

## Five values

- 1–2 Ground and planes: start with `rendom scene new`, build terrain (`rendom model land`), and frame dark near mass against bright far planes.
- 3–4 Models and strokes: add baked hero meshes, paint key strokes into models (`rendom guide paint`), and keep frame paint-over for stills only.
- 5–6 Growth and wind: grow unique trees (`rendom guide grow`), scatter forests (`rendom guide plant`), and set one scene `wind` for everything.
- 7–8 Air and light: place valley fog, clouds, or crest ribbons (`rendom guide air`), aim low raking `light.key`, and add one warm accent.
- 9–10 Look and clip: lay `gouache` lightly over it (`rendom guide pictures`), aim camera `target` at midground, render `fast`, check, and export clip.

We aim for painted cinema, not photorealism: fog, wind, blown sand, light in clear planes, and strokes built into the models where the eye should rest. Keep silhouettes clean, few big planes, contrast between near and far, and one colour accent. Preview live in `rendom play`, verify sequences with `rendom film check`, and export final sequences with `rendom export clip` (`rendom guide clip`, `rendom guide speed`).

## Picture

Run `rendom guide style --picture` to write `style.png` from the example above (a gouache evening dune shot with a single accent traveller).

## Usual mistake

- Aiming camera `target` too close under `gouache` or painting over moving frames: target midground for depth planes, and paint strokes into models.
