# Looking at Stills and Checking Sequences

Draw one checked still at any moment with `rendom frame`, and validate whole rendered sequences with `rendom film check`.

## Example

```sh gpu
rendom scene new --name look_demo --by anna
rendom clock set end 2 --by anna
rendom scene add keep class=tower size=[10,10,20] on=ground --by anna
rendom frame --scene scene.json --at 0f --out out/look_0.png
```

```json expect
{"ok": true, "command": "frame", "data": {"file": "out/look_0.png", "frame": 0, "tick": 0, "size": [540, 960], "samples": 32, "passes": [{"name": "camera"}], "check": {"verdict": "pass"}}, "next": []}
```

## Five values

- `--at TIME`: check start (`0f`), mid-motion (`20f` or `hit-0.15`), or landed (`hit`); draw to a fresh `--out` path (default `out/f_NNNNN.png`) after each edit so you can compare both stills.
- `data.check` & `data.file`: the PNG is written atomically only when all checks pass (`verdict: "pass"`).
- `data.gpu_ms` / `data.wall_ms` / `data.passes`: per-pass timings on the card and wall clock (progress goes to stderr; default quality `draft`, 32 samples).
- `rendom film check --scene scene.json --dir out/draft`: checks a whole sequence on CPU for missing frames, wrong sizes, exposure, still stretches, and unexplained brightness jumps (`--range A..B`, `--check-regions`).
- Multiple scenes (`--scene a.json --scene b.json`): cuts, strikes, and held steps across all listed scenes are allowed; unlisted scenes or mismatched time files fail (`film.no_scene`, `film.other_time`).

What is there already: `rendom scene show`. All values: `rendom help frame`, `rendom help film check`, `rendom guide sheets`, `rendom guide rendering`.

## Picture

Run `rendom guide looking --picture` to write `looking.png` from the example above (checked draft still drawn by `rendom frame`).

## Usual mistake

- Overwriting the same `--out` path before looking at both versions: pick a new `--out` name or use `rendom compare`.
- Running `rendom film check` on a multi-scene render without passing `--scene` for every scene (`film.no_scene`) or after mixing two time files (`film.other_time`).
