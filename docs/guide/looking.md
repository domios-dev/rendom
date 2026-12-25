# Looking at Your Scene and Checking Sequences

Inspect individual moments with `rendom frame`, and validate whole rendered sequences with `rendom film check`.

## Example: render one checked still (needs GPU card)

With `scene.json` and `time.json` in your working folder (from `rendom guide start`):

```sh gpu
rendom frame --scene scene.json --at 0f --out out/look_0.png
```

Expected JSON envelope on stdout:

```json expect
{"ok": true, "command": "frame", "data": {"file": "out/look_0.png", "frame": 0, "tick": 0, "size": [540, 960], "samples": 32, "passes": [{"name": "camera"}], "check": {"verdict": "pass"}}, "next": []}
```

## Reading the `rendom frame` answer

- `data.file`: output path written on disk (missing parent folders are created automatically; the file appears only after all checks pass).
- `data.frame`, `data.tick`, `data.seconds`, `data.shot`: resolved moment and active shot.
- `data.size`, `data.samples`, `data.quality`: rendered image resolution and sample count (`draft` defaults to `540x960`, 32 samples).
- `data.gpu_ms`, `data.wall_ms`, `data.passes`: per-pass GPU timings.
- `data.card` and `data.check`: GPU info and file integrity verdict (`"pass"`).

Stderr logs one short progress line per pipeline stage.

## Checking motion and edits

Render key moments with `--at` (frame, seconds, or strike offset):
- Start: `--at 0f`
- Mid-motion: `--at 20f` or `--at box.hit-0.15`
- Landed: `--at 24f` or `--at box.hit`

After editing `scene.json`, write to a new `--out` path (for example `out/v1.png`, `out/v2.png`) and inspect both PNGs.

## Checking a rendered sequence (`rendom film check`)

After `rendom render draft` (or `look` / `final`), check every rendered frame on disk without using the GPU:
- Usage: `rendom film check --scene scene.json --dir out/draft [--time FILE] [--range A..B] [--check-regions]`
- A film of many scenes: give `--scene` once for each of them. Cuts, strikes and held steps of all scenes are no jumps.
- Frames that were drawn with another time file are named (`film.other_time`) before anything is compared; frames of a scene that is not given are `film.no_scene`.
- Checks: missing or unreadable frames, wrong dimensions, leftover temp files, dark/burnt exposure share, frozen still stretches, unexpected brightness jumps (allowing jumps on strikes and shot cuts), and optional single-frame `--check-regions` glitches.
- Exits `0` when clean or `6` (`check.*`) with exact frame numbers and next steps.

## All available commands

```sh
rendom guide list commands --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "commands", "items": [{"name": "frame"}]}}
```

Next: `rendom guide rendering`, `rendom guide errors`.
