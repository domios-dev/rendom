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

- **Brushes** (`rendom paint list --kind brushes`): `bristle`, `dry`, `ink`, `gouache`, `oil`, `chalk`, `airbrush`, `smear`, `eraser`, `watercolour`, and `lift`.
- **Stamps** (`rendom paint list --kind stamps`): `moss`, `crack`, `rust`, `scratch`, `leaf`, `mud`, `drop`, `stain`, or PNG folders via `cut-sheet`.
- **Places** (`--where`): `all`, `part:<name>`, `top`, `bottom`, `side`, `edges`, `upper-edges`, `cracks`, `under-ledges`, `rain-runs`, `lit`, `ground`; combine with `+`, `,`, `!`.
- **Recipes** (`rendom paint recipe`): `old`, `dusty`, `wet`, `mossy`, `rusty`, `sunbleached`, and `hand-painted`; every recipe expands into undoable strokes.
- **History & tiles**: strokes save in JSON with `--seed`, write `before_after` PNGs, undo cleanly, and export `rendom.paint.tile/1` via `export-tile`.

## Picture

Run `rendom guide paint --picture` to write `paint.png`.

## Usual mistake

- Passing pixels instead of places on a model: use `--where cracks` with `--size 0.04m`, or `--out copy.glb` when experimenting.
