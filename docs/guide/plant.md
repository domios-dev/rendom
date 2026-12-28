# Plant: Forests and Undergrowth by Rules

Place trees, shrubs, and ground plants across a landscape from a heightfield and ecological rules via `rendom scene plant`. Same seed always gives the same forest.

## Example

```sh
rendom scene plant --preset taiga --out out/taiga_demo --dry-run
```

```json expect
{"ok": true, "command": "scene plant", "data": {"dry_run": true, "seed": 17}}
```

## Five values

- Height and tree line: `min_height_m`, `max_height_m`, and `tree_line_m` set elevation bands; canopy trees thin and stunt near the tree line and stop above it.
- Slope and sun: `max_slope_deg` keeps cliffs bare; `sun_preference` (`-1` shade to `+1` sun) with `sun_azimuth_deg` splits north and south slopes.
- Water and paths: nothing grows below `water_level_m`, inside `rivers` polylines, or inside `paths` polylines.
- Wetness and neighbours: `min_spacing_m` holds stems apart; `nursery` clusters young trees or ferns around parent trees; `dense_variant` selects bare-trunk crowns inside dense stands.
- Composition overrules rules: `overrides` (`clear`, `suppress`, `boost`), `--compose` plans, `--compose-mask` PNGs, and hand-placed `heroes` always win where the picture needs a gap or a sentinel.

Outputs are binary `.rtab` copy tables (pre-sorted in 48 m Morton cells for GPU culling and LODs) plus `grow_report.json`. Reference each `.rtab` from a `Build::Copies` object in `scene.json`. Run `rendom help scene plant` for every flag.

## Picture

Run `rendom guide plant --picture` to write `plant.png` showing a mountain valley forest planted by elevation, slope, river, path, and composition overrides.

## Usual mistake

- Passing a heightmap without matching `--bounds` and `--elevation`: read `bounds` and `elevation_range` from your land report so plants sit cleanly on the ground.
