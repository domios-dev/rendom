# Model Workshop

Build light, bevelled multi-part models from primitives (including panelled ball, fluted shaft, acanthus leaf, and bas-relief), simplify baked skins, and check closedness, stars and UVs.

## Example

```sh
rendom model part add stool.json top board --size 0.44,0.44,0.05 --bevel 6mm --at 0,0,0.45
rendom model part add stool.json leg post --radius 0.028 --height 0.44 --bevel 4mm --at 0.16,0.16,0.22 --mirror x,y
rendom model make stool.json --out stool.glb --slang stool.slang --preview stool-wire.png
rendom model check stool.glb --size 1024
```

```json expect
{"ok": true, "command": "model check", "data": {"closed": true}}
```

## Five values

- `model make` and `model part add`: build closed star-free parts (`board`, `post`, `cone`, `turned`, `swept`, `plate`, `frame`, `roof`, `knob`, `hewn`, `ball`, `fluted_shaft`, `leaf`, `volute`, `relief`, `mesh`).
- Hard shapes in parts JSON: `ball` (panelled sphere such as a football, by polyhedron with seam depth/dome), `fluted_shaft` (entasis + rounded flutes), `leaf` and `volute` (repeated via `repeat: ring`), `mesh` (repeat any closed `.glb` part).
- `model relief`: turn 3D models (`--models`), a 16-bit height PNG (`--height`), or an RGB normal map (`--from-normal` / `--normal-map`) into a silhouette-aligned bas-relief on a `plate`, `cylinder`, or `mesh`.
- Bevels and wear: round every hard edge (`--bevel 3-6mm` wood, `8-20mm` stone, `1-3` segments) and add seeded `--wear` chips.
- `model check`: reports triangles, per-part closedness, stars, razor edges, coplanar face fights, UV overlap and texel density.

## Hard shapes and relief examples

File `hard_parts.json`:

```text hard_parts.json
{"name":"hard_demo","uv_size":512,"parts":[
  {"name":"panel_ball","primitive":{"kind":"ball","radius_m":0.11,"polyhedron":"truncated_icosahedron","subdivisions":2,"seam_width_mm":5.0,"seam_depth_mm":1.5,"dome_mm":1.3},"at_m":[-0.5,0,0.11]},
  {"name":"shaft","primitive":{"kind":"fluted_shaft","bottom_radius_m":0.16,"top_radius_m":0.14,"height_m":1.2,"entasis_mm":6.0,"flutes":16,"samples_per_flute":6,"axial_rings":10},"at_m":[0.4,0,0.6],"bevel_mm":5.0},
  {"name":"acanthus","primitive":{"kind":"leaf","height_m":0.22,"width_m":0.12,"lobes":5,"curl_deg":78.0,"subdivisions_u":8,"subdivisions_v":12},"at_m":[0.4,0,1.05],"repeat":{"kind":"ring","count":6,"radius_m":0.14}}
]}
```

```sh
rendom model make hard_parts.json --out hard_parts.glb
rendom model relief --models hard_parts.glb --height-size 128x64 --height-out frieze.png --surface plate --width 0.8 --band-height 0.4 --depth 14 --subdivs 32,16 --map-size 256 --out plaque.glb
```

## Picture

Run `rendom guide workshop --picture` to write `workshop.png` from the stool example above.

## Usual mistake

- Melting multi-board furniture into one voxel skin: build solid assemblies as separate closed bevelled parts so joints stay clean.
