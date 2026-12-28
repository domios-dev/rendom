# Brushes, Stamps and Washes

Paint strokes, cutout stamps, and simulated watercolour washes onto models, scene objects, or 2D canvases by name and place, with before/after previews and exact undo.

## Example

```sh
rendom paint stroke canvas.paint.json --canvas 256x256 --where line:0.1,0.6;0.5,0.3;0.9,0.6 --brush gouache --colour vermilion --size 0.12 --name first --seed 7
rendom paint stroke canvas.paint.json --where line:0.2,0.2;0.8,0.8 --brush oil --colour ultramarine --size 0.10 --name second --seed 9
rendom paint undo canvas.paint.json --name second
```

```json expect
{"ok": true, "command": "paint undo", "data": {"removed": 1, "remaining_strokes": 1}}
```

## Five rules

- **Brushes** (`rendom paint list --kind brushes`): `bristle`, `dry`, `ink`, `gouache`, `oil` (impasto relief), `chalk`, `airbrush`, `smear`, `eraser`, `watercolour` (simulated dark edges, granulation, blooms, glazes), and `lift`.
- **Stamps** (`rendom paint list --kind stamps`): built-in `moss`, `crack`, `rust`, `scratch`, `leaf`, `mud`, `drop`, `stain`, or any RGBA PNG/folder. Use `rendom paint cut-sheet` to slice a generated stamp sheet cleanly.
- **Places on 3D models** (`--where`): `all`, `part:<name>`, `top`/`upper`, `bottom`, `side`, `edges`, `upper-edges`, `cracks`, `under-ledges`, `rain-runs`, `lit`, `outline`, `ground`/`low`, `between:a:b`, `box:...`, `mask:<png>`. Combine with `+` (and), `,` (or), `!` (not).
- **Recipes** (`rendom paint recipe`): `old`, `dusty`, `wet`, `mossy`, `rusty`, `sunbleached`, and `hand-painted` (form-following gouache strokes). Every recipe expands into undoable strokes.
- **Non-destructive & deterministic**: every stroke is stored in JSON with its `--seed`, returns a side-by-side `before_after` PNG, can be undone by `--name`, `--by`, or `--last`, and exports to `rendom.paint.tile/1` via `rendom paint export-tile`.

## Picture

Run `rendom guide paint --picture` to write `paint.png`.

## Usual mistakes

- Passing pixels instead of places on a model: use `--where cracks` or `--where upper-edges` and `--size 0.04m`.
- Forgetting `--out` when experimenting on a shared `.glb`: pass `--out copy.glb` or undo with `rendom paint undo`.
