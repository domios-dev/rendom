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

- `--at TIME`: start (`0f`), mid-motion (`20f`), strike (`hit-0.15`), or list (`1.2,4.8`); use `--out` (default `out/f_NNNNN.png`, `{frame}`, `{scene}`) to avoid overwriting.
- `data.check`, `data.file`, `data.gpu_ms`, `data.passes`: PNG writes only on `verdict: "pass"`; logs go to stderr; `--quality` defaults to `draft`.
- `rendom film check --scene scene.json --dir out/draft`: checks a rendered sequence for missing frames, exposure and jumps; one `--scene` per scene.
- `rendom watch --at 1.2 --out out/now.png` redraws on save (clay by default); `rendom serve --quality final` keeps the GPU warm for JSON-line still requests (`{"at":"20f","out":"out/f.png"}`).
- `rendom play --shot main --samples 2`: plays a shot in a window in film time, dropping late frames and following saves; Space pauses.

Watch the exported clip with its sound if you can (`rendom guide rendering`); else read it as a series (`rendom guide sheets`). What is there: `rendom scene show`. More: `rendom help frame`, `rendom help serve`, `rendom help play`, `rendom help film check`.

## Picture

Run `rendom guide looking --picture` to write `looking.png` from the example above (checked draft still drawn by `rendom frame`).

## Usual mistake

- Overwriting the same `--out` file before comparing both versions: pick a new `--out` name or use `rendom compare`.
