# Shot Paint: Stick Painted Frames onto 3D Models

Capture one frame, paint over it in any image editor, and project only changed pixels onto 3D meshes.

## Example

```sh gpu
rendom model part add block.json stone hewn --size 0.5,0.4,0.4 --bevel 12mm --out block.glb
rendom scene mesh add stone block.glb height=1.2 on=floor at=[0,-1.6] --by studio
rendom shot paint start main --at 0f --scene scene.json --quality fast --out paint_0f
rendom shot paint auto paint_0f/clean.png --from paint_0f --strokes 180 --out painted.png
rendom shot paint put painted.png --from paint_0f --out-scene painted.scene.json --thing stone --atlas 512
```

```json expect
{"ok": true, "command": "shot paint put", "data": {"source_untouched": true, "out_scene": "painted.scene.json"}}
```

## Five values

- Capture: `rendom shot paint start SHOT --at FRAME --scene FILE --out DIR` writes `clean.png`, depth, normals, IDs, and `paint.json`.
- Project: `rendom shot paint put PAINT.png --from DIR --out-scene NEW.scene.json` diffs changed pixels, or reads alpha on transparent PNGs.
- Safe output: writes painted meshes and `_paint.png` maps beside `--out-scene` with relative paths and digests, leaving the source untouched.
- Every look: paint sits in a separate overpaint layer, showing true colours in plain, `ink`, `gouache`, and custom `.slang` shaders.
- Surface limits: static meshes without UVs auto-unwrap around the paint; UV-mapped rigs keep bones; copies and un-UV'd rigs are refused.

Only front-facing, unoccluded pixels receive paint; grazing faces fade smoothly and hidden surfaces behind foreground objects stay clean during camera moves.

## Picture

Run `rendom guide shot-paint --picture` to write `shot-paint.png` (a painted stone block seen from an orbited camera angle).

## Usual mistake

- Passing the source scene to `--out-scene` or naming a `copies` object with `--thing`: write a new scene beside the source.
