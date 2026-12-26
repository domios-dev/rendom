# Choosing with the Eyes: Sheets, Variants, and Compare

Compare looks, knobs, moments, and variants side by side with `sheet`, `compare`, and `variant`.

## Example

```sh gpu
rendom scene new --name sheet_demo --by anna
rendom scene set looks.slate.preset wet_slate --by anna
rendom scene add keep class=tower size=[10,10,22] on=ground look=slate --by anna
rendom sheet --knob slate.soaked --values 0,0.5,1 --at 0f --out out/soaked.png
```

```json expect
{"ok": true, "command": "sheet", "data": {"file": "out/soaked.png"}}
```

## Five values

- `sheet --knob THING.KNOB --at T`: draws low, default, high side by side (default quality `draft`); accepts `--values V1,V2,V3`.
- `sheet --every S` / `--strikes` / `--shot N` / `--at T1,T2`: contact grids with time and strike badges (`--max` caps tiles).
- `variant new NAME --set KEY VAL`: tries edits without changing `scene.json` (accepts `slate.soaked` or dotted paths), then `variant sheet` / `keep` / `rm`.
- `compare A B --at T`: places two revisions, variants, qualities (`--fit` rescales), or PNGs side by side with a difference panel.
- `scene apply FILE --dry-run --sheet --at T`: previews a batch change before/after in one sheet without writing a revision.

Watch an exported clip with its sound if you can; use `--strikes` or `--every` sheets when reading motion as a series. More: `rendom scene show`, `rendom help sheet`, `rendom help variant`, `rendom help compare`, `rendom guide list presets`.

## Picture

Run `rendom guide sheets --picture` to write `sheets.png` from the example above (a knob sheet comparing `slate.soaked` at `0`, `0.5`, and `1`).

## Usual mistake

- Comparing two qualities without `--fit` (`compare.size`), exceeding `--max` (`sheet.too_many`), or keeping a conflicting variant (`variant.conflict`).
