# Time, Ticks, and Tracks

Address any moment by frame, seconds, or strike, and animate look or picture knobs over time with `tracks`.

## Example

File `track.txt`:

```text track.txt
set looks.win.preset candle_window looks.win.values.glow 0.2
set tracks.win.glow [{"at":0,"value":0.2,"ease":"hold"},{"at":"hit","value":0.2,"ease":"smooth"},{"at":1.6,"value":4}]
add lantern class=tower size=[10,10,18] on=ground look=win
```

```sh gpu
rendom scene new --name track_demo --by anna
rendom clock set hit --at 1.0 --by anna
rendom scene apply track.txt --by anna
rendom sheet --at 0.5,1.25,1.7 --out out/time.png
```

```json expect
{"ok": true, "command": "sheet", "data": {"file": "out/time.png"}}
```

## Five values

- Ticks & `rate`: `48,000 ticks = 1 s`; `rate: [24, 1]` (24 fps) gives `2,000 ticks/frame` (`time.json` when no `clock.json` exists).
- `--at TIME`: frame (`24f`, zero-based), bare seconds (`1.0`, no `s`), or strike offset (`hit+0.2`, `hit-0.1`).
- `tracks.<look>.<knob>`: keyframe list `[{"at", "value", "ease"}]` animating any scalar knob (or `picture.bare`) via `rendom scene apply`.
- `ease` (default `"line"`): shapes the stretch **after** its key — `"line"` even, `"hold"` step, `"smooth"` S-curve, `"in"`, `"out"`, `"stop"`, `"spline"`.
- Shader track: a custom track named `window_light` reads in Slang with `import names; filmValue(VALUE_WINDOW_LIGHT)`.

Motion without a rig: animate lights, fog, or look knobs with `tracks`, set scene `wind` for foliage, air, and `cloth`, or keyframe the `camera` (`rendom guide wind`, `rendom guide camera`). More: `rendom clock show`, `rendom guide clock`, `rendom guide motions`, `rendom guide list presets`.

## Picture

Run `rendom guide time --picture` to write `time.png` from the example above (held dim before `hit`, rising smoothly, then bright at `1.7`).

## Usual mistake

- Putting `ease` on the landing key instead of the starting key, or ordering keys out of time (`scene.key_order`, `clock.outside`).
