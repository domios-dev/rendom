# Model Workshop

Build light, bevelled multi-part models from primitives, simplify baked skins, and check closedness, stars and UVs.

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

- `model make` and `model part add`: build closed star-free parts (`board`, `post`, `cone`, `turned`, `swept`, `plate`, `frame`, `roof`, `knob`, `hewn`).
- Bevels and wear: round every hard edge (`--bevel 3-6mm` wood, `8-20mm` stone, `1-3` segments) and add seeded `--wear` chips.
- `model fit`: bake named distance functions from one `.slang` file alone and fit clean primitives to each part.
- `model light` and `model regions`: simplify single-skin organic forms by `--triangles` or `--error` with six-view silhouette checks.
- `model check`: reports triangles, per-part closedness, stars, razor edges, coplanar face fights, UV overlap and texel density.

Pass `--slang FILE.slang` to `model make` to emit the matching formula with board-aligned wood grain or warped stone noise (`rendom guide textures`).

## Picture

Run `rendom guide workshop --picture` to write `workshop.png` from the example above (wire preview of the five-part bevelled stool).

## Usual mistake

- Melting multi-board furniture into one voxel skin: build solid assemblies as separate closed bevelled parts so joints stay clean.
