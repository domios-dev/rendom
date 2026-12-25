# Time, Ticks, Strikes, and Tracks

RENDOM measures time in whole **ticks**: `48,000 ticks = 1 second` (one 48 kHz audio sample).

## Example `time.json`

```json time
{"rate": [24, 1], "end": 240000, "strikes": {"box.hit": 48000, "cut": 150500}}
```

- `rate`: `[frames, seconds]` as a fraction, e.g. `[24, 1]` (24 fps, `2,000 ticks/frame`), `[30, 1]` (`1,600 ticks/frame`), or `[24000, 1001]`.
- `end`: film length in ticks (`240,000 ticks = 5.0 s = 120 frames` at 24 fps).
- `strikes`: map of named moments (`"box.hit"`, `"cut"`) to ticks.

A film with a voice has a `clock.json` instead, whose strikes hang on spoken words. It is taken first, `time.json` only without it: `rendom guide clock`.

## Three ways to write `--at` (or times in a scene)

All three below resolve to frame `26` with the `time.json` above (`box.hit = 48,000` ticks = `1.0 s`):
- Frame number: `26f` (zero-based; `0f` is the first frame).
- Seconds: `1.07` (rounded to nearest tick, then mapped to frame).
- Strike expression: `box.hit+0.08` or `box.hit-0.25` (strike tick plus/minus seconds).

Check `rendom frame` help for `--at` and `--time`:

```sh
rendom help frame --json
```

```json expect
{"ok": true, "command": "help", "data": {"name": "frame", "usage": "rendom frame ...", "args": [{"name": "--scene"}]}}
```

## Frame rounding rule

- `frame_to_tick(f)` rounds **up** to a whole tick.
- `tick_to_frame(t)` returns the **first frame at or after tick `t`**. An event belongs to that frame.
- Valid frames satisfy `frame_to_tick(f) < end`. Asking for `-1f` or `120f` (when `end = 240000` at 24 fps) fails with `clock.outside` (exit 3).

## Tracks in `scene.json`

`tracks` animate scalar values over time without recompiling shaders:

```json
"tracks": {
  "window_light": [
    {"at": 0, "value": 0, "ease": "hold"},
    {"at": "box.hit", "value": 1, "ease": "smooth"}
  ]
}
```

- Keys must be in strictly increasing time order (`scene.key_order`).
- Before the first key and after the last key, the track holds the boundary value.
- Supported `ease` values: `"line"` (default), `"hold"`, `"smooth"`, `"in"`, `"out"` (alias `"stop"`), `"spline"`.
- A film shader reads track `window_light` via `import names; filmValue(VALUE_WINDOW_LIGHT)`.

Next: `rendom guide motions`, `rendom guide shaders`.
