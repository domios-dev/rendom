# Procedural Landscapes

Build a crack-free, star-free terrain model from a `*.land.json` stack of landforms, erosion, heightmaps, pads, maps and clumped scatter.

## Example

```text valley.land.json
{"schema":"rendom.land/1","seed":42,"size":[240,240],"grid":128,"wind_degrees":25,"focus":[{"at":[0,-30],"radius":50,"cell":2}],"lod":{"min_cell":2,"max_cell":16,"tile_cells":8},"rings":[{"name":"land","radius":180,"texture_size":256}],"layers":[{"kind":"base","form":"dunes","height":18,"wavelength":75,"style":"mixed","slip_degrees":33},{"kind":"flatten","at":[0,-30],"size":[30,20],"falloff":8}],"material":{"preset":"dunes"}}
```

```sh gpu
rendom scene new --name land_demo --by anna
rendom model land valley.land.json --out meshes/valley.glb --maps maps --mask-size 128 --no-gpu
rendom scene mesh add terrain meshes/valley.glb width=240 class=free size_reason="dunes" on=ground --by anna
rendom scene set s1.camera.0.pos "[0,-130,36]" s1.camera.0.target "[0,15,6]" s1.camera.0.vfov 34 --by anna
rendom frame --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `layers`: `base`, drawn `ridges`, `rock_cliff` (3D strata/cracks on slopes > `38°`), `basalt` (hex columns), `overhang`, erosion, heightmaps, `flatten`, `path`.
- Drawn `ridges`: set `crests` points, `sharpness` (`0.98`–`1`), `spur_strength` (`0.65`–`0.85`), `concavity` (`2.1`–`2.3`), `soften` (metres that round peaks and ribs off, `0` as drawn), and `valley_height` `2.5` m above river height.
- Dream & composed flags: `--layers` (`coast`, `rock_cliff`, `basalt`, `arch`, `hoodoo`, `floating_islands`), `--gravity`, `--skyline`, `--leading-line`, `--focus`, `--sun`.
- Land `preset` under `material` (distinct from `guide list presets`): `dunes`, `mountain`, `canyon`, `coast`, `basalt`, `meadow`, `karst`, `coral`, `custom`.
- `rings`, `--maps DIR`, `--scatter DIR`: bake per-ring PBR maps, `height16.png` / `masks_rgba.png` for `scene plant`, and sloped `.rtab` copy tables.

Cliff over the sea: run `rendom model land --layers coast,rock_cliff --preset basalt --out cliff.glb --no-gpu`, add a `material.water` plane (`colour`, `ripple_height`) at sea level (replace or sink default `ground`), and set `calm_water` on finish when needed (`rendom guide speed`). Place objects on sculpted land with `on=<name> at=[x,y] sink=0.2`, and query elevation with `rendom probe <name> --xy X,Y`. For a real DEM range pass `--from-heightmap dem16.png --size 26000,26000 --relief 2650 --preset mountain --out mountain.glb --maps maps`. All options: `rendom help model land`.

## Picture

Run `rendom guide land --picture` to write `land.png` from the example above (a seeded dune field with a levelled camp pad).

## Usual mistake

- Using one ring on a multi-kilometre world or setting `valley_height` equal to river height: add a `near` ring and keep `valley_height` `2.5` m above water.
