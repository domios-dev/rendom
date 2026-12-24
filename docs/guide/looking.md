# Looking at Your Scene

Today you inspect a scene by rendering checked stills with `rendom frame`.

## Example: render one checked still (needs GPU card)

With `scene.json` and `time.json` in your working folder (from `rendom guide start`):

```sh gpu
rendom frame --scene scene.json --at 0f --out out/look_0.png
```

Expected JSON envelope on stdout:

```json expect
{"ok": true, "command": "frame", "data": {"file": "out/look_0.png", "frame": 0, "tick": 0, "size": [540, 960], "samples": 32, "passes": [{"name": "camera"}], "check": {"verdict": "pass"}}, "next": []}
```

## Reading the JSON answer

- `data.file`: output path written on disk (missing parent folders are created automatically; the file appears only after all checks pass).
- `data.frame`, `data.tick`, `data.seconds`, `data.shot`: resolved moment and active shot.
- `data.size`, `data.samples`, `data.quality`: rendered image resolution and sample count (`draft` defaults to `540x960`, 32 samples).
- `data.gpu_ms`, `data.wall_ms`, `data.passes`: per-pass GPU timings (`move`, `build`, `camera`, `trace`, `surface`, `ask`, `shadow`, `light`).
- `data.card`: GPU name and driver string.
- `data.check`: file integrity check (`verdict: "pass"`).

Stderr logs one short progress line per pipeline stage (`scene`, `core`, `gpu`, `shader`, `motion`, `graph`, `render`, `image`, `output`, `check`, `cli`).

## Inspecting motion and edits

Render key moments with `--at` (frame, seconds, or strike offset):
- Start: `--at 0f`
- Mid-motion: `--at 20f` or `--at box.hit-0.15`
- Landed: `--at 24f` or `--at box.hit`

After editing `scene.json`, write to a new `--out` path (for example `out/v1.png`, `out/v2.png`) and inspect both PNGs.

## Current CLI scope

Run `rendom guide list commands` to see every command built into this binary:

```sh
rendom guide list commands --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "commands", "items": [{"name": "frame"}]}}
```

Note: Contact sheet, diff, and probe commands are not in `rendom` yet. Use `rendom frame` for stills today.

Next: `rendom guide rendering`, `rendom guide errors`.
