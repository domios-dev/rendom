# Brushes, Stamps and Washes

Paint strokes, cutout stamps, and watercolour washes onto models, scene objects, or canvases by name and place, with preview and undo.

## Example

```sh
rendom paint stroke art.paint.json --canvas 256x256 --where "line:0.1,0.6;0.9,0.5" --brush gouache --colour vermilion
rendom paint stroke art.paint.json --where "line:0.2,0.2;0.8,0.8" --brush oil --colour ultramarine --name second
rendom paint undo art.paint.json --name second
```

```json expect
{"ok": true, "command": "paint undo", "data": {"removed": 1, "remaining_strokes": 1}}
```

## Five values

- **Paint into models (primary)**: `rendom paint model ROCK.glb --out OUT.glb --strokes 200 --flow auto --loose 0.4` bakes 3-scale directional strokes into `.glb` maps.
- **Brushes & stamps** (`rendom paint list`): `bristle`, `dry`, `ink`, `gouache`, `oil`, `chalk`, `airbrush`, `smear`, `eraser`, `watercolour`, `lift`, and stamp packs.
- **Places** (`--where`): `all`, `part:<name>`, `top`, `bottom`, `side`, `edges`, `upper-edges`, `cracks`, `under-ledges`, `rain-runs`, `lit`, `ground`; combine with `+`, `,`, `!`.
- **Recipes & layers**: `rendom paint recipe` (`old`, `dusty`, `wet`, `mossy`, `rusty`, `hand-painted`) expands into undoable strokes; `film.picture_strokes` attaches baked land/sky paint layers under `gouache`.
- **Still overpaint (exception)**: for one static frame only, capture via `rendom shot paint start`, then run `rendom shot paint auto LOOK.png --from DIR --out OUT.png`. To stick painted frames onto 3D meshes across camera moves, see `rendom guide shot-paint`.

Put strokes into the models (`--strokes 160`–`240`, `--part NAME` on multi-material terrain) so brushwork moves cleanly with the camera and leaves ~30% quiet surface for the look (`rendom guide pictures`). For static stills, always pass `--from DIR` on `shot paint auto` (`--strokes 400`–`700` on open dunes, `--loose 0.36`) so dark silhouettes stay razor-clean.

## Picture

Run `rendom guide paint --picture` to write `paint.png`.

## Usual mistake

- Omitting `--part` on terrain in `paint model` or painting over moving shots: scope terrain strokes with `--part`, and reserve `shot paint auto` for stills.
