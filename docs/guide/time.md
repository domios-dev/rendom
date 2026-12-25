# Time, Ticks, and Tracks

Address any moment by frame, seconds, or strike, and animate look or picture knobs over time with `tracks`.

## Example

```text track.txt
set looks.win.preset candle_window looks.win.values.glow 0.2
set tracks.win.glow [{"at":0,"value":0.2,"ease":"hold"},{"at":"hit","value":4.0,"ease":"smooth"}]
```

```sh
rendom scene new --name track_demo --by anna
rendom clock set end 2 --by anna
rendom clock set hit --at 1.0 --by anna
rendom scene apply track.txt --by anna
rendom scene add lantern class=tower size=[10,10,18] on=ground look=win --by anna
```

```json expect
{"ok": true, "command": "scene add", "data": {"rev": 3, "check": {"failed": 0}}}
```

## Five values

- Ticks & `rate`: `48,000 ticks = 1 s`; `rate: [24, 1]` (default 24 fps) gives `2,000 ticks/frame` (`end: 96000` = 2 s = 48 frames in `time.json` when no `clock.json` exists).
- `--at` forms: frame (`24f`, zero-based), bare seconds (`1.0`, no `s`), or strike offset (`hit+0.2`, `hit-0.1`); resolves to the first frame at or after that tick.
- `tracks.<look>.<knob>`: keyframe list `[{"at", "value", "ease"}]` animating any scalar knob (or `picture.bare`) without recompiling shaders; write via `rendom scene apply FILE --by anna`.
- `ease` (default `"line"`): `"line"` (even), `"hold"` (step jump), `"smooth"` (soft S-curve), `"in"` (accelerates), `"out"` / `"stop"` (brakes to rest), `"spline"`.
- Custom track in shaders: a track named `window_light` is read in Slang with `import names; filmValue(VALUE_WINDOW_LIGHT)`.

What is there already: `rendom scene show` and `rendom clock show`. All values: `rendom guide list presets`, `rendom guide clock`, `rendom guide motions`, `rendom help frame`.

## Picture

Run `rendom guide time --picture` to write `time.png` from the example above (contact strip before and at `hit` showing `tracks.win.glow` switching on).

## Usual mistake

- Putting track keys out of time order (`scene.key_order`) or requesting a frame outside `0f..end` (`clock.outside`).
- Passing `--at 1.0s` (`clock.bad_time`): seconds take no `s` suffix (`1.0` or `24f`).
