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

- `layers`: stack `base` landforms, drawn `ridges`, GPU erosion, heightmaps, `slang` functions, `overhang`, flat pads, paths, cliffs, and basalt.
- Drawn `ridges`: set `crests` points, `sharpness` (`0.98`–`1`), `spur_strength` (`0.65`–`0.85`), `concavity` (`2.1`–`2.3`), and `valley_height` `2.5` m above river height.
- Dream & composed flags: `--layers` (`arch`, `hoodoo`, `floating_islands`, `ring_world`), `--gravity` (`0.33`, `3.0`, `radial_in`), `--skyline`, `--leading-line`, `--focus`, and `--sun`.
- `rings` & `--maps DIR`: bake per-ring albedo, normal, roughness, and AO into the `.glb`, plus `height16.png` and `masks_rgba.png` for `scene plant`.
- `--scatter DIR`: writes `.rtab` copy tables placed on the surface, tilted to the slope, and clumped by terrain masks.

For a real mountain range in one command (from a 16-bit elevation PNG), pass `--from-heightmap`: `rendom model land --from-heightmap dem16.png --size 26000,26000 --relief 2650 --camera -1600,1820 --target 100,8600 --preset mountain --out mountain.glb --maps maps`. Same `seed` builds the exact same crack-free, star-free mesh every time. All options: `rendom help model land`.

## Picture

Run `rendom guide land --picture` to write `land.png` from the example above (a seeded dune field with a levelled camp pad).

## Usual mistake

- Using one ring on a multi-kilometre world or setting `valley_height` equal to river height: add a `near` ring and keep `valley_height` `2.5` m above water.
