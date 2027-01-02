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

- `model make` / `model part add`: build bevelled star-free parts (`board`, `post`, `turned`, `swept`, `ball`, `fluted_shaft`, `leaf`, `volute`, `relief`, `mesh`).
- A bevelled board in JSON: `{"name":"b","primitive":{"kind":"board","size_m":[0.5,0.4,0.08]},"at_m":[0,0,0],"bevel_mm":14,"bevel_segments":2}`. Hard shapes: `ball` (panelled football), `fluted_shaft` (entasis + flutes), `leaf` and `volute` (with `repeat: ring`), `mesh` (imported GLB).
- `model relief`: turn `--models`, 16-bit `--height`, or `--from-normal` into a silhouette-aligned bas-relief on a `plate`, `cylinder`, or `mesh`.
- Bevels and wear: round every hard edge (`--bevel 3-6mm` wood, `8-20mm` stone, `1-3` segments) and add seeded `--wear` chips.
- `model check`: reports triangles, per-part closedness, stars, razor edges, coplanar face fights, UV overlap and texel density.

```text hard_parts.json
{"name":"demo","uv_size":512,"parts":[
 {"name":"b","primitive":{"kind":"ball","radius_m":0.11,"subdivisions":2},"at_m":[-0.4,0,0.11]},
 {"name":"s","primitive":{"kind":"fluted_shaft","bottom_radius_m":0.15,"top_radius_m":0.13,"height_m":1.0}},
 {"name":"l","primitive":{"kind":"leaf","height_m":0.2,"width_m":0.1},"repeat":{"kind":"ring","count":6,"radius_m":0.1}}
]}
```

```sh
rendom model make hard_parts.json --out hard.glb
rendom model relief --models hard.glb --height-size 64x32 --height-out f.png --map-size 256 --out p.glb
```

## Picture

Run `rendom guide workshop --picture` to write `workshop.png` from the example above (wire preview of the five-part bevelled stool).

## Usual mistake

- Melting multi-board furniture into one voxel skin: build solid assemblies as separate closed bevelled parts so joints stay clean.
