# Clock: Voice, Words, and Strikes

Manage `clock.json`, tie strikes to spoken words so new voice takes move the film automatically, and export subtitles.

## Example

```sh
rendom scene new --name clock_demo --by anna
rendom clock set end 2 --by anna
rendom clock set lamp.on --at 0.5 --by anna
rendom clock set lamp.off --at lamp.on+1 --by anna
rendom clock show
```

```json expect
{"ok": true, "command": "clock show", "data": {"end": {"frames": 48, "seconds": 2.0}, "strikes": [
  {"name": "lamp.on", "seconds": 0.5, "bound": false},
  {"name": "lamp.off", "seconds": 1.5, "bound": false}
]}}
```

## Five values

- `clock set end N` / `NAME --at T`: writes `clock.json` (supersedes `time.json`), sets length in seconds (24 fps), or places a strike.
- `clock import LINES TAKES`: loads `[[start_s, id, text]]` with `<id>_t1.wav` and `<id>_t1.json` (`characters`, `character_start_times_seconds`, `character_end_times_seconds`).
- `clock set NAME --on "id:words"`: binds a strike to spoken words (`--edge` default `start`, `--add` default `0`, `--nth N`).
- `clock retake ID TAKE`: swaps a voice take, reporting `bound_strikes`, `fixed_strike_notices`, `frames_out_of_date`, `scene_faults` (`--ripple` on `clock.overrun`).
- `clock set mix FILE` & `clock export srt`: pins final audio (`clock.changed_file` if altered) and exports subtitles.

What is there already: `rendom clock show`. All flags: `rendom help clock` and `rendom guide time`.

## Picture

Run `rendom guide clock --picture` to write `clock.png` from the example above (a strike sheet marking `lamp.on` and `lamp.off`).

## Usual mistake

- Editing `time.json` after `clock.json` exists: `clock.json` always wins; change timing only with `rendom clock set` or `rendom clock retake`.
