# Plant: Ecological Forests on Terrain

Scatter trees, shrubs, and undergrowth across a landscape into deterministic .rtab copy tables using `rendom scene plant`.

## Example

```text forest.grow.json
{"schema":"rendom.grow/1","seed":7,"bounds":[-60,-60,60,60],"flat_height_m":0.0,"paths":[{"name":"trail","points":[[0,-60],[0,60]],"half_width_m":5.0,"margin_m":2.0}],"species":[{"name":"spruce","layer":"canopy","variants":3,"count":40,"min_height_m":-5.0,"max_height_m":200.0,"max_slope_deg":35.0,"min_spacing_m":6.0,"scale_range":[0.8,1.25]}]}
```

```sh
rendom scene plant --spec forest.grow.json --out out/forest --seed 7
```

```json expect
{"ok": true, "command": "scene plant", "data": {"dry_run": false, "total_placed": 40}}
```

## Five values

- `--spec FILE` & `--out DIR`: read `rendom.grow/1` ecological rules and write one deterministic `.rtab` copy table per species plus `grow_report.json`.
- `--heightmap PNG` & `--masks PNG`: pass `height16.png` and `masks_rgba.png` from `rendom model land` with `--bounds` and `--elevation` in metres.
- Ecological rules in `species`: `min_height_m`, `max_height_m`, `tree_line_m`, `max_slope_deg`, `sun_preference`, `wetness_preference`, `min_spacing_m`, `scale_range`, and `nursery` clustering.
- Exclusions and heroes: `rivers` and `paths` keep trails open; `overrides` (`clear`, `boost`) and `heroes` always overrule procedural placement.
- `--compose FILE` & `--compose-mask PNG`: import calm and detail zones from `rendom compose from`; use `--dry-run` to inspect counts first.

Reference each written `.rtab` file and digest from a `copies` object in `scene.json` (`rendom guide tables`, `rendom guide scene`), pointing `of` at your grown tree variants (`rendom guide grow`). Same seed and inputs always emit bit-identical tables. Full flags and error codes: `rendom help scene plant`.

## Picture

Run `rendom guide plant --picture` to write `plant.png` from the example above (placed spruce counts and trail/spacing rejections from `rendom scene plant`).

## Usual mistake

- Planting dense undergrowth across the whole map without distance bounds or leaving pale ground under far trees: bound understory near the camera.
