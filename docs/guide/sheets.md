# Choosing with the Eyes

Choose looks, sizes, and timing by seeing sheets and comparisons instead of guessing numbers.

## Example

```sh
rendom guide list presets wet_slate --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "presets", "name": "wet_slate", "item": {"kind": "material.slate"}}}
```

```sh
rendom size sheet cube --out out/size_cube.png
```

```json expect
{"ok": true, "command": "size sheet", "data": {"name": "cube", "class": "block", "file": "out/size_cube.png"}}
```

## Five tools

- **Knob sheet** (`rendom sheet --knob LOOK.KNOB --at T`): draws low, default, and high side by side without changing `scene.json`. Works for looks (`slate.wet`), parts (`tower.roof`), and operators (`box.power`).
- **Presets** (`"preset": "wet_slate"`): starting points for looks and lights (`rendom guide list presets`). Overrides go beside `"preset"` or in `"values"`.
- **Contact sheets** (`rendom sheet --every S`, `--strikes`, `--shot N`, `--at T1,T2`): grids with frame, time, and strike badges (`--strikes` draws before, at, and after).
- **Compare & variants** (`rendom compare A B --at T`, `rendom variant new`, `rendom variant sheet`, `rendom variant keep`, `rendom variant rm`): compare revisions, variants, qualities (`--fit` for different sizes), or PNGs; `rendom variant keep` commits one revision.
- **Try a batch first** (`rendom scene apply FILE --dry-run --sheet --at T`): renders before and after in one sheet without writing a revision.

## Usual mistakes

- Comparing different qualities without `--fit` fails with `compare.size`.
- Keeping a variant after a later revision changed the same field fails with `variant.conflict` showing both values.
- More tiles than `--max` fails with `sheet.too_many` and names the step that fits.
