# Model Maps and Painting

Unwrap clean UV atlases, bake normal and grain maps from heavy forms or formulas, and project painted views onto a model.

## Example

```sh
rendom model part add block.json stone hewn --size 0.6,0.5,0.4 --bevel 14mm --wear 4mm --out block.glb
rendom model unwrap block.glb --out uv.glb --layout layout.png --size 512
rendom model maps block.glb uv.glb --out baked.glb --maps maps --size 512
rendom model paint baked.glb --atlas maps/colour.png --out painted.glb
```

```json expect
{"ok": true, "command": "model paint", "data": {"file": "painted.glb"}}
```

## Five values

- `model unwrap`: packs non-overlapping UV islands into one square atlas and reports coverage and texels per metre.
- `model maps`: bakes tangent-space normal, colour, height, roughness, ambient occlusion and material IDs with padded island gutters.
- Formula grain: `model maps --function NAME=FILE.slang --colour-function NAME_colour` aligns wood grain along each board and uses warped stone noise.
- `model views` and `model paint`: export six orthographic views to paint outside, then project them back by view angle.
- Scene import: `rendom scene mesh add` applies base colour, normal and roughness maps consistently in both Fast and Final.

Keep painted view framing and alpha unchanged when passing `--view front=front.png` to `model paint`; hidden surfaces fill from nearby atlas paint.

## Picture

Run `rendom guide textures --picture` to write `textures.png` from the example above (packed UV atlas layout of the hewn block).

## Usual mistake

- Using repeated sine waves for stone or cross-grain wood, or painting shadows into colour: use warped noise, board-aligned grain and flat albedo.
