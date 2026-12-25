# Looking at Stills and Checking Sequences

Draw one checked still at any moment with `rendom frame`, and validate whole rendered sequences with `rendom film check`.

## Example

```sh gpu
rendom scene new --name look_demo --by anna
rendom scene add keep class=tower size=[10,10,20] on=ground --by anna
rendom frame --scene scene.json --at 0f --out out/look_0.png
```

```json expect
{"ok": true, "command": "frame", "data": {"file": "out/look_0.png", "frame": 0, "tick": 0, "size": [540, 960], "samples": 32, "gpu_ms": 12.0, "wall_ms": 40.0, "passes": [{"name": "camera"}], "check": {"verdict": "pass"}}, "next": []}
```

## Five values

- `--at TIME`: check start (`0f`), mid-motion (`20f`), or strike (`hit-0.15`); write a fresh `--out` path (default `out/f_NNNNN.png`) to compare.
- Several moments: `--at 1.2,4.8 --out "out/v2_{frame}.png"` pays the start once; several `--scene` too, with `{scene}`. The answer lists `data.frames`.
- `data.check`, `data.file`, `data.gpu_ms`, `data.passes`: the PNG is written only when all checks pass (`verdict: "pass"`); logs go to stderr; `--quality` defaults to `draft`.
- `rendom film check --scene scene.json --dir out/draft`: checks rendered sequences on CPU for missing frames, exposure, and jumps (`--check-regions`).
- Multiple `--scene` flags: cuts and strikes across listed scenes are allowed; unlisted scenes or mismatched clocks fail (`film.no_scene`, `film.other_time`).

What is there already: `rendom scene show`. All values: `rendom help frame`, `rendom help film check`, `rendom guide sheets`, `rendom guide rendering`.

## Picture

Run `rendom guide looking --picture` to write `looking.png` from the example above (checked draft still drawn by `rendom frame`).

## Usual mistake

- Overwriting the same `--out` file before comparing both versions: pick a new `--out` name or use `rendom compare`.
