# Procedural Landscapes

Build a crack-free, star-free terrain model from a `*.land.json` stack of landforms, erosion, heightmaps, flat pads, paths, maps and clumped scatter.

## Example

```text valley.land.json
{"schema":"rendom.land/1","seed":42,"size":[240,240],"grid":128,"wind_degrees":25,"focus":[{"at":[0,-30],"radius":50,"cell":2}],"lod":{"min_cell":2,"max_cell":16,"tile_cells":8},"rings":[{"name":"land","radius":180,"texture_size":256}],"layers":[{"kind":"base","form":"dunes","height":18,"wavelength":75,"style":"mixed","slip_degrees":33},{"kind":"flatten","at":[0,-30],"size":[30,20],"falloff":8}],"material":{"preset":"dunes"}}
```

```sh gpu
rendom scene new --name land_demo --by anna
rendom model land valley.land.json --out meshes/valley.glb --maps maps --mask-size 128 --no-gpu
rendom scene mesh add terrain meshes/valley.glb size=[240,240,18] class=free size_reason="dune landscape" on=ground --by anna
rendom scene set s1.camera "{}" s1.camera.eye_z 18 s1.camera.vfov 34 s1.camera.want.terrain.height 70 --by anna
rendom frame --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `layers` (`base`, `noise`, `terraces`, `erosion`, `slang`, `heightmap`, `flatten`, `path`, `basalt`, `rock_cliff`): stack landforms (`plain`, `hills`, `ridge`, `massif`, `dunes`, `canyon`, `coast`), hydraulic and thermal erosion on GPU, 16-bit PNG heightmaps, 3D normal-direction cliff rock strata, level yards, and bevelled basalt columns.
- `size` & `focus`: works from a `100` m yard to `40000` m ranges; triangles stay dense near `focus` and sharp ridges, coarse far away, with exact 2:1 edge stitching (zero cracks, zero stars).
- `rings`: concentric texture parts (`near`, `mid`, `far`) bake albedo, tangent-space normal maps (with wind ripples near), roughness, and horizon AO into the `.glb`.
- `--maps DIR`: writes `height16.png`, `mask_{slope,height,wetness,wind}.png`, `masks_rgba.png`, and per-ring maps.
- `--scatter DIR`: writes binary `.rtab` copy tables (`Build::Copies`) placed on the surface, tilted to the slope, and grouped in natural clumps by masks.

For a real mountain range in one command (e.g. a 16-bit public-domain USGS 3DEP elevation PNG kept outside the repository), pass `--from-heightmap`: `rendom model land --from-heightmap dem16.png --size 26000,26000 --relief 2650 --camera -1600,1820 --target 100,8600 --flatten -1600,1825,40,30 --preset mountain --out mountain.glb --maps maps`. Place large terrains with `class=free size_reason="..."` and let Cluster-LOD in `fast` (`rendom guide speed`) hold frame time under budget. Same `seed` builds the exact same mesh every time. All options: `rendom help model land`.

## Picture

Run `rendom guide land --picture` to write `land.png` from the example above (a seeded dune field with a levelled camp pad).

## Usual mistake

- Using one texture ring on a multi-kilometre world: add a `near` ring (`radius` ~200 m, `texture_size` 2048) so close ripples stay sharp while far ranges stay light.
