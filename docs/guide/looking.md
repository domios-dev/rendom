# Looking at Your Scene

Today you inspect a scene by rendering checked stills with `rendom frame`.

## Example: render one frame from the fixture (needs GPU card)

```sh gpu
rendom frame --scene tests/fixtures/first/scene.json --at 22f --out out/look_22.png
```

Expected JSON envelope on stdout:

```json expect
{"ok": true, "command": "frame", "data": {"file": "out/look_22.png", "frame": 22, "tick": 44000, "size": [540, 960], "samples": 8, "passes": [], "check": {"verdict": "pass"}}, "next": []}
```

## Reading the JSON answer

- `data.file`: path written on disk (only appears after all checks pass).
- `data.frame`, `data.tick`, `data.seconds`, `data.shot`: resolved moment and active shot.
- `data.size`, `data.samples`, `data.quality`: rendered image resolution and sample count.
- `data.gpu_ms`, `data.wall_ms`, `data.passes`: per-pass GPU timings (`move`, `build`, `camera`, `trace`, `surface`, `ask`, `shadow`, `light`).
- `data.card`: GPU name and driver string.
- `data.check`: file integrity check (`verdict: "pass"`).

Stderr logs one progress line per crate (`scene`, `core`, `gpu`, `shader`, `motion`, `graph`, `render`, `image`, `output`, `check`, `cli`).

## Inspecting motion and edits

Render key moments with `--at` (frame, seconds, or strike offset):
- Before motion: `--at 0f`
- Mid-flight: `--at 20f` or `--at box.hit-0.15`
- Landed: `--at 24f` or `--at box.hit`

After editing `scene.json`, write to a new `--out` path (for example `out/v1.png`, `out/v2.png`) and inspect the images side by side.

## Current CLI scope

Run `rendom guide list commands` to see every command built into this binary:

```sh
rendom guide list commands --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "commands", "items": []}}
```

Note: Contact sheet, diff, and probe CLI commands are not wired into `rendom` yet. Use `rendom frame` for stills today.

Next: `rendom guide rendering`, `rendom guide errors`.
