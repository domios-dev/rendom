# Composition

Search diverse camera and light views on one numbered sheet, check rules without a total beauty mark, learn taste, and build from a picture.

## Example

```sh gpu
rendom scene new --name framing --by anna
rendom scene add keep class=tower size=[10,10,30] on=ground --by anna
rendom compose find --subject keep --count 9 --seed 42 --out out/views.png
rendom compose choose 1 --from out/views.png --by anna
rendom compose check --subject keep --at 0f --overlay out/check.png
```

```json expect
{"ok": true, "command": "compose check"}
```

## Five values

- `compose find --subject NAME [--mood ...]`: varies camera and light; shows author `#0` beside 9 to 12 diverse views with 2 to 3 outsiders.
- `compose choose N --from SHEET --by NAME`: writes editable camera wishes and logs choices to `compose_taste.jsonl` outside git (`rendom compose taste`).
- `compose check [--at T | --range A..B | --cuts]`: reports calibrated warnings (`<= 10%` false positives) with place and repair command; never a total mark.
- `--mode arrange` moves set objects under a fixed camera; `--range A..B` checks moving shots for dead moments between keyframes.
- `compose check` info notes cover three-grey split, scale hierarchy, silhouette, OkLab colour, fulcrum balance, leading lines, depth planes, and border/tangent hints.

Run `rendom help compose find` or `rendom help compose check` for every flag, mood, and rule name.

## Picture

Run `rendom guide composition --picture` to write `composition.png` from the example above (author camera `#0` beside ranked views `#1..#9` and outsiders).

## Usual mistake

- Judging a shot by one score or flat grey clay: keep `--light-search on` so value masses separate, and always inspect full-size frames by eye.
