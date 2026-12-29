# Plant: Ecological Forests on Terrain

Scatter trees, shrubs, and undergrowth across a landscape into deterministic .rtab copy tables using `rendom scene plant`.

## Example

```text slope.land.json
{"schema":"rendom.land/1","seed":17,"size":[280,280],"origin":[0,115],"grid":160,"wind_degrees":15,"focus":[{"at":[0,115],"radius":140,"cell":2.0}],"lod":{"min_cell":2.0,"max_cell":14,"tile_cells":8},"rings":[{"name":"land","radius":220,"texture_size":256}],"layers":[{"kind":"ridges","crests":[{"points":[[-140,215,54],[0,230,62],[140,210,50]],"slope_degrees":22,"concavity":1.15,"width":220,"spur_strength":0.10,"sharpness":0.80,"skyline_relief":0.06}],"river":{"points":[[-140,42],[0,46],[140,40]],"height":7.0,"width":20.0,"far_width":20.0,"depth":1.5,"bank":28.0},"valley_height":9.0,"slope_degrees":22,"concavity":1.15,"spur_strength":0.10,"spur_spacing":55.0,"sharpness":0.80,"skyline_relief":0.06,"warp":1.5,"blend":"replace"}],"material":{"preset":"mountain","snow_line":44}}
```

```text forest.grow.json
{"schema":"rendom.grow/1","seed":17,"bounds":[-140,-25,140,255],"water_level_m":8.5,"tree_line_m":35.0,"tree_line_fade_m":5.0,"rivers":[{"name":"river","points":[[-140,42],[0,46],[140,40]],"half_width_m":14.0,"margin_m":4.0}],"overrides":[{"kind":"clear","shape":"circle","at":[-55,0],"radius_m":55.0}],"species":[{"name":"spruce","layer":"canopy","variants":1,"count":240,"min_height_m":9.2,"max_height_m":38.0,"max_slope_deg":35.0,"min_spacing_m":6.5,"scale_range":[0.75,1.25],"sink_m":0.7}]}
```

```sh
rendom model land slope.land.json --out slope.glb --maps maps --mask-size 160 --no-gpu
rendom scene plant --spec forest.grow.json --heightmap maps/height16.png --elevation 5.5,62.1 --out out/forest
```

```json expect
{"ok": true, "command": "scene plant", "data": {"dry_run": false}}
```

## Five values

- `--spec FILE` & `--out DIR`: read `rendom.grow/1` ecological rules and write one deterministic `.rtab` copy table per species plus `grow_report.json`.
- `--heightmap PNG` & `--masks PNG`: pass `height16.png` and `masks_rgba.png` from `rendom model land` with `--bounds` and `--elevation` in metres.
- Ecological rules in `species`: `min_height_m`, `max_height_m`, `tree_line_m`, `max_slope_deg`, `sun_preference`, `wetness_preference`, `min_spacing_m`, `scale_range`, and `nursery` clustering.
- Exclusions and heroes: `rivers` and `paths` keep trails open; `overrides` (`clear`, `boost`) and `heroes` always overrule procedural placement.
- `--compose FILE` & `--compose-mask PNG`: import calm and detail zones from `rendom compose from`; use `--dry-run` to inspect counts first.

Reference each written `.rtab` file and digest from a `copies` object in `scene.json` (`rendom guide tables`, `rendom guide scene`), pointing `of` at your grown tree variants (`rendom guide grow`). Same seed and inputs always emit bit-identical tables. Full flags and error codes: `rendom help scene plant`.

## Picture

Run `rendom guide plant --picture` to write `plant.png` from the example above (spruces planted by elevation and slope above an open river, below bare rock).

## Usual mistake

- Planting dense undergrowth across the whole map without distance bounds or leaving pale ground under far trees: bound understory near the camera.
