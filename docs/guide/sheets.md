# Choosing with the Eyes: Sheets, Variants, and Compare

Compare looks, knobs, moments, and scene variants side by side with `sheet`, `compare`, and `variant` instead of guessing numbers.

## Example

```sh gpu
rendom scene new --name sheet_demo --by anna
rendom clock set end 2 --by anna
rendom scene set looks.slate.preset wet_slate --by anna
rendom scene add keep class=tower size=[10,10,22] on=ground look=slate --by anna
rendom sheet --knob slate.soaked --values 0,0.5,1 --at 0f --out out/soaked.png
```

```json expect
{"ok": true, "command": "sheet", "data": {"file": "out/soaked.png"}}
```

## Five values

- `sheet --knob THING.KNOB --at T`: draws low, default, and high side by side (default quality `draft`) without editing `scene.json`; accepts looks (`slate.soaked`, `slate_*.soaked`), parts (`tower.roof`), and operators (`box.power`), plus `--values V1,V2,V3`.
- `sheet --every S` / `--strikes` / `--shot N` / `--at T1,T2`: contact grids with frame, time, and strike badges (`--max` caps tile count).
- `variant new NAME --set PATH VAL`: tries multi-knob changes without touching `scene.json` (use `looks.<name>.values.<knob>` or `keep.look slate`), then `variant sheet`, `variant keep --by NAME`, `variant rm`.
- `compare A B --at T`: places two revisions, variants, qualities (`--fit` rescales mismatched sizes), or PNGs side by side with an enlarged difference panel.
- `scene apply FILE --dry-run --sheet --at T`: previews a batch change before/after in one sheet without writing a revision.

What is there already: `rendom scene show`. All values and presets: `rendom help sheet`, `rendom help variant`, `rendom help compare`, `rendom guide list presets`.

## Picture

Run `rendom guide sheets --picture` to write `sheets.png` from the example above (a knob sheet comparing `slate.soaked` at `0`, `0.5`, and `1` side by side).

## Usual mistake

- Comparing two qualities without `--fit` (`compare.size`), asking for more tiles than `--max` (`sheet.too_many`), or keeping a variant after a later edit changed the same field (`variant.conflict`).
- Writing `slate.soaked` instead of `looks.slate.values.soaked` in `variant new --set`: `sheet --knob` uses `<look>.<knob>`, while `scene set` and `variant new --set` use full dotted paths.
