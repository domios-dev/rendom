# Looking at Stills and Checking Sequences

Draw checked stills with `rendom frame`, validate sequences with `rendom film check`, and judge motion as a clip with sound or a series.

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
- `rendom film check --scene scene.json --dir out/draft`: checks a rendered sequence for missing frames, exposure and jumps; a `--scene` for each scene in it.
- `rendom watch --at 1.2 --out out/now.png`: stays open and draws again after each save, in clay unless `--quality` says more; stop it with Ctrl+C.

Watch the exported clip with its sound if you can (`rendom guide rendering`); else read it as a series (`rendom guide sheets`). What is there: `rendom scene show`. More: `rendom help frame`, `rendom help film check`.

## Picture

Run `rendom guide looking --picture` to write `looking.png` from the example above (checked draft still drawn by `rendom frame`).

## Usual mistake

- Overwriting the same `--out` file before comparing both versions: pick a new `--out` name or use `rendom compare`.
