# Shot in Our Style

Take a shot in our style from an empty folder to a clip in ten steps — clear silhouettes, big planes, wind, fog, and a light painted look.

## Example

```text dune.land.json
{"schema":"rendom.land/1","seed":19,"size":[700,700],"origin":[0,160],"grid":192,"wind_degrees":8,"focus":[{"at":[6,35],"radius":140,"cell":1.8}],"lod":{"min_cell":1.8,"max_cell":20,"tile_cells":8},"rings":[{"name":"near","radius":180,"texture_size":256},{"name":"far","radius":520,"texture_size":128}],"layers":[{"kind":"ridges","crests":[{"points":[[24,-40,14],[12,18,22],[1,56,28],[-16,110,42],[-42,175,48],[-22,240,36]],"slope_degrees":33,"concavity":1.25,"width":170,"spur_strength":0.0,"sharpness":1.0,"skyline_relief":0.0},{"points":[[68,25,18],[94,105,46],[128,200,62]],"slope_degrees":33,"concavity":1.25,"width":170,"spur_strength":0.0,"sharpness":1.0,"skyline_relief":0.0}],"valley_height":4.0,"slope_degrees":33,"concavity":1.25,"spur_strength":0.0,"sharpness":1.0,"skyline_relief":0.0,"warp":0.0,"blend":"replace"}],"material":{"preset":"dunes"}}
```

```json scene
{
  "schema": "rendom.scene/1", "name": "evening_shot", "frame": [1920, 1080], "seed": 77,
  "wind": {"direction": 8, "speed": 13.5, "gust_size": 34, "gust_strength": 0.88, "turbulence": 0.55, "seed": 77},
  "objects": [
    {"name": "traveller", "class": "person", "size": [1.026, 0.806, 1.967], "at": [12, 18, 65], "yaw": 165, "hangs": "crest", "look": "cloak", "build": {"kind": "mesh", "file": "traveller_far.glb", "digest": "474154dbd2e25cdf348853f46afff8b62d15730de8d7ba91eb37eb9bbc3603d0", "parts": {"cloak": "cloak", "sack": "dark", "boots": "dark", "staff": "staff"}}},
    {"name": "crest_plume", "class": "air", "size": [140, 220, 60], "at": [0, 130, 40], "look": "plume", "build": {"kind": "volume", "shape": "ribbon", "seed": 5, "radius": 17.5, "path": [[-4,-64,-9.2],[-10.9,-41.1,-2.5],[-18,-15.2,3.2],[-28,6,6.4],[-42.4,42.3,8.3],[-35,75,4.2]]}}
  ],
  "looks": {
    "sand": {"kind": "material.mesh", "values": {"tint": [1.0, 0.78, 0.56], "roughness": [0.95]}},
    "cloak": {"kind": "material.plain", "values": {"colour": [0.038, 0.045, 0.058], "roughness": [0.96]}},
    "dark": {"kind": "material.plain", "values": {"colour": [0.022, 0.025, 0.032], "roughness": [0.96]}},
    "staff": {"kind": "material.plain", "values": {"colour": [0.16, 0.11, 0.07], "roughness": [0.88]}},
    "plume": {"kind": "air.volume", "values": {"albedo": [1.0, 0.86, 0.62], "dense": [2.4], "anvil": [1.0], "scale": [4.2], "coverage": [0.75], "detail": [0.85], "rise": [0.36], "curl": [0.18]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.955, 0.25, 0.13], "colour": [1.0, 0.42, 0.06], "strength": [4.2], "size": [0.6]}},
    "sky": {"kind": "light.sky", "values": {"low": [0.42, 0.70, 0.99], "high": [0.015, 0.13, 0.76], "fall": [0.48], "glow": [0.90, 0.52, 0.24], "glow_way": [-0.955, 0.25, 0.06], "glow_size": [14.0], "fill": [0.002, 0.006, 0.18], "fill_up": [0.98]}}
  },
  "shots": [{"name": "s1", "from": 0, "to": 4, "shutter": 0, "camera": [{"at": 0, "pos": [6.5, -2.0, 23.6], "target": [2.0, 65.0, 29.0], "vfov": 38}]}]
}
```

```json time
{"rate": [24, 1], "end": 192000, "strikes": {}}
```

```text shot.txt
set terrain.look sand terrain.into ["traveller"] traveller.at [12,18,22.92]
```

```sh gpu
rendom model land dune.land.json --out meshes/dunes.glb --no-gpu
rendom scene mesh add terrain meshes/dunes.glb width=700 at=[0,160,32.89] hangs=terrain --by anna
rendom scene apply shot.txt --by anna
rendom render fast --scene scene.json --range 0f..4f --out out --video out/clip.mp4
```

```json expect
{"ok": true, "command": "render fast", "data": {"dry_run": false, "video": "out/clip.mp4"}}
```

## Five values

- **Painted cinema, not photorealism**: clear silhouettes, few big planes, contrast between near and far, and one colour accent.
- **Strokes live in the models**: paint brushwork into hero `.glb` meshes; keep frame overpaint (`rendom shot paint auto`) for stills only.
- **Light look on top**: lay `gouache` lightly over finished light and air for stepped tones, depth haze, and paper tooth.
- **One wind moves everything**: set scene `wind` once so cloth, foliage, fog, clouds, and crest ribbons stay in step.

1. Start an empty folder: `rendom scene new --name evening --by anna` creates scene and clock.
2. Build sculpted ground: `rendom model land` (`rendom guide land`) shapes clear near, mid, and far planes.
3. Add baked hero models: `rendom scene mesh add` (`rendom guide making`) places solid meshes with bevelled edges.
4. Paint key strokes into models: `rendom paint model` (`rendom guide paint`) adds form-following brushwork that moves cleanly.
5. Grow and plant living forms: `rendom model tree` and `rendom scene plant` (`rendom guide grow`, `rendom guide plant`).
6. Set one scene wind: `rendom scene wind set` (`rendom guide wind`) drives cloth, foliage, and air together.
7. Place fog, clouds, and crest ribbons: add `air.volume` and `air.cloud` (`rendom guide air`) for depth and motion.
8. Aim low raking light and one accent: point `light.key` across the silhouette and give the focal figure one colour.
9. Lay `gouache` over the frame: set `film.picture` (`rendom guide pictures`) and aim camera `target` at the midground.
10. Render, check, and export: preview in `rendom play`, draw clips with `rendom render fast --video`, keep 16.6 ms (`rendom guide speed`).

Ready starting scenes with our settings live in `examples/desert` and `examples/island`.

## Picture

Run `rendom guide style --picture` to write `style.png` from the example above (an S-curve dune crest, hooded traveller, and wind-torn sand plume).

## Usual mistake

- Aiming camera `target` too close under `gouache` or painting over moving frames: target midground for depth planes, and paint strokes into models.
