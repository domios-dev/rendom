# Air: Valley Fog, Clouds, and Blown Sand

Place 3D valley fog, shadowed clouds, smoke, and wind-torn crest ribbons in fast renders under one scene wind.

## Example

```text ridge.land.json
{"schema":"rendom.land/1","seed":23,"size":[600,600],"origin":[0,0],"grid":192,"wind_degrees":14,"focus":[{"at":[0,0],"radius":160,"cell":2.5}],"lod":{"min_cell":2.5,"max_cell":20,"tile_cells":8},"rings":[{"name":"land","radius":450,"texture_size":256}],"layers":[{"kind":"ridges","crests":[{"points":[[-220,-100,92],[-110,-45,82],[-32,25,28]],"slope_degrees":36,"concavity":1.9,"width":140,"spur_strength":0.3,"sharpness":0.95,"skyline_relief":0.12},{"points":[[38,0,32],[125,60,102],[230,110,122]],"slope_degrees":36,"concavity":1.9,"width":150,"spur_strength":0.3,"sharpness":0.95,"skyline_relief":0.12},{"points":[[-180,210,115],[0,240,155],[190,220,120]],"slope_degrees":35,"concavity":1.8,"width":180,"spur_strength":0.22,"sharpness":0.92,"skyline_relief":0.10}],"valley_height":10.0,"slope_degrees":36,"concavity":1.9,"spur_strength":0.28,"spur_spacing":60.0,"sharpness":0.94,"skyline_relief":0.11,"warp":3.5,"blend":"replace"}],"material":{"preset":"mountain"}}
```

```text air.txt
set frame [1920,1080]
set looks.mist.kind air.volume looks.mist.values.albedo [0.95,0.97,1.0] looks.mist.values.dense 0.072 looks.mist.values.height_fall 0.50 looks.mist.values.scale 68 looks.mist.values.coverage 0.85 looks.mist.values.softness 0.45 looks.mist.values.multi_scatter 1.1 looks.mist.values.wind 1 looks.mist.values.curl 0.6
set looks.plume.kind air.volume looks.plume.values.albedo [1.0,0.94,0.82] looks.plume.values.dense 2.4 looks.plume.values.anvil 1.0 looks.plume.values.scale 5.5 looks.plume.values.coverage 0.78 looks.plume.values.rise 0.42 looks.plume.values.curl 0.25
set looks.cloud.kind air.cloud looks.cloud.values.dense 0.052 looks.cloud.values.coverage 0.62 looks.cloud.values.scale 180 looks.cloud.values.shadow 0.85
set looks.sun.kind light.key looks.sun.values.direction [-0.90,0.22,0.34] looks.sun.values.colour [1.0,0.78,0.52] looks.sun.values.strength 3.4
set looks.sky.kind light.sky looks.sky.values.low [0.62,0.72,0.86] looks.sky.values.high [0.16,0.28,0.52] looks.sky.values.fill [0.12,0.15,0.22]
set wind {"direction":14,"speed":12,"gust_size":28,"gust_strength":0.65,"turbulence":0.5}
add valley_fog class=air size=[400,300,62] at=[0,15,38] look=mist build.kind=volume build.shape=slab
add crest_plume class=air size=[220,160,80] at=[145,70,105] look=plume build.kind=volume build.shape=ribbon build.radius=38 build.seed=5 build.path=[[-41.6,-23.5,-13.7],[-11.0,-5.2,-1.1],[30.8,16.7,9.7],[70.6,35.5,13.4]]
add clouds class=air size=[900,800,60] at=[0,160,210] look=cloud casts=true build.kind=volume build.shape=slab
set s1.camera.0.pos [-12,-210,64] s1.camera.0.target [10,60,64] s1.camera.0.vfov 40
```

```sh gpu
rendom scene new --name air_demo --by anna
rendom model land ridge.land.json --out meshes/ridges.glb --no-gpu
rendom scene mesh add terrain meshes/ridges.glb width=600 at=[0,0,82.32] hangs=terrain --by anna
rendom scene apply air.txt --by anna
rendom frame --scene scene.json --at 0f --quality fast_half --out out/air.png
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `build.kind` `"volume"` (`class: "air"`): shapes `box`, `sphere`, `slab`, `path`, `ribbon`, `mould`, or `grid`; evaluated in `fast` and `fast_half`.
- Valley fog (`air.volume` slab): set `height_fall` above `0.35` (`0.5`–`0.7`), `dense` `0.015`–`0.07`, `scale` `65`–`140` m, `coverage` `0.55`–`0.85`, `curl` `0.6`.
- Clouds (`air.cloud` slab): set `dense` `0.03`–`0.08`, `coverage` `0.5`–`0.68`, `scale` `180`–`450` m, `shadow` `0.85`, `casts: true` to shade ground.
- Blown sand (`air.volume`, `shape: "ribbon"`): give crest `path` points, `radius` `12`–`18` m and `anvil` `1` for plumes (`1.3` m, `0` for snakes).
- One scene `wind` moves all air: set `direction`, `speed`, `gust_size`, `gust_strength`, `turbulence`; frames stay stateless, so stills match clips.

Set `air.fog` with `froxel` `1` to evaluate scene-wide fog in the same 3D grid with shadowed lamps. Narrow `light.spot` beams (`angle` `15`, `beam` `20`–`65`) draw as smooth turning cones in froxel fog (`+2.3 ms` at 1080p, `0 ms` without; place the lamp outside any `casts: true` glass or railing). Place clouds inside the upper camera frustum so they stay visible; `air.smoke` uses the same volume knobs with `absorb` and `rise`. All knobs: `rendom guide list materials volume`, `rendom guide list materials cloud`, `rendom guide fog`, `rendom guide wind`.

## Picture

Run `rendom guide air --picture` to write the example picture (valley fog between sculpted ridges, clouds overhead, and a wind plume off the right crest).

## Usual mistake

- Putting `dense` above `0.2` on kilometre slabs (turns into a wall) or writing `colour` instead of `albedo` on `air.volume`.
