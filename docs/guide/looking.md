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

- `--at TIME`: start (`0f`), mid-motion (`20f`), strike (`hit-0.15`), or list (`1.2,4.8`); use `--out` (default `out/f_NNNNN.png`, `{frame}`, `{scene}`).
- `--view NAME` (default `film`): `film`, `clay`, `wire`, `depth`, `normals`, or `light`; `--quality` defaults to `draft` (`samples`, `passes`).
- `data.check`, `data.file`, `data.gpu_ms`: PNG writes only on `verdict: "pass"` (`--check-regions` checks boxes); logs go to stderr.
- `rendom film check --scene scene.json --dir out/draft`: checks sequences for missing frames, exposure, and jumps (`film.no_scene`, `film.other_time`).
- `watch`, `serve`, `play`: `watch` redraws on save (clay); `serve --quality final` answers warm JSON-line stills; `rendom play` scrubs live (`rendom guide play`).

Watch exported clips with sound if you can (`rendom guide rendering`), else use strips (`rendom guide sheets`). More: `rendom help frame`, `rendom help serve`, `rendom help film check`.

## Picture

Run `rendom guide looking --picture` to write `looking.png` from the example above (checked draft still drawn by `rendom frame`).

## Usual mistake

- Overwriting the same `--out` file before comparing both versions: pick a new `--out` name or use `rendom compare`.
