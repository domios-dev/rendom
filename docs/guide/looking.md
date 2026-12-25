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

- `data.file`: the picture; it is there only if all checks passed (`data.check`).
- `data.frame`, `data.tick`, `data.seconds`, `data.shot`: which moment it is.
- `data.gpu_ms`, `data.wall_ms`, `data.passes`: how long each pass took.

## Checking motion and edits

Render key moments with `--at` (frame, seconds, or strike offset):
- Start: `--at 0f`
- Mid-motion: `--at 20f` or `--at box.hit-0.15`
- Landed: `--at 24f` or `--at box.hit`

After a change take a new `--out` and look at both pictures.

## Checking a rendered sequence (`rendom film check`)

After `rendom render draft` (or `look` / `final`), check every rendered frame on disk without using the GPU:
- Usage: `rendom film check --scene scene.json --dir out/draft [--time FILE] [--range A..B] [--check-regions]`
- A film of many scenes: give `--scene` once for each of them. Cuts, strikes and held steps of all scenes are no jumps.
- Frames that were drawn with another time file are named (`film.other_time`) before anything is compared; frames of a scene that is not given are `film.no_scene`.
- Checks: missing or unreadable frames, wrong sizes, too dark or burnt, stretches that stand still, jumps of brightness that no strike or cut explains, and with `--check-regions` faults in single frames.
- Exits `0` when clean or `6` (`check.*`) with exact frame numbers and next steps.

## All available commands

```sh
rendom guide list commands --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "commands", "items": [{"name": "frame"}]}}
```

Next: `rendom guide rendering`, `rendom guide errors`.
