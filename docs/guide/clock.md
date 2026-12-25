# Clock: Voice, Words, and Strikes

Manage `clock.json`, tie strikes to spoken words so new voice takes move the film automatically, and export subtitles.

## Example

```sh
rendom scene new --name clock_demo --by anna
rendom scene add keep class=tower size=[8,8,18] on=ground --by anna
rendom clock set end 2 --by anna
rendom clock set lamp.on --at 0.5 --by anna
rendom clock set lamp.off --at lamp.on+1 --by anna
rendom clock show
```

```json expect
{"ok": true, "command": "clock show", "data": {"end": {"frames": 48, "seconds": 2.0}, "strikes": [{"name": "lamp.off", "seconds": 1.5, "bound": false}]}}
```

## Five values

- `clock set end N` / `NAME --at T`: creates `clock.json` (supersedes `time.json`), sets duration in seconds (default 24 fps), or adds a fixed strike (`--remove` deletes it).
- `clock import LINES TAKES`: reads `[[start_s, id, text], ...]` with `<id>_t1.wav`/`.mp3` and letter timings `<id>_t1.json` (`characters`, `character_start_times_seconds`, `character_end_times_seconds`).
- `clock set NAME --on "id:words"`: binds a strike to spoken words (`--add 0` default, `--edge start` default or `end`, `--nth 1` default); `clock set id --start 2.4` shifts a line with its strikes.
- `clock retake ID TAKE`: replaces a voice take and reports `bound_strikes`, `fixed_strike_notices`, `frames_out_of_date`, and `scene_faults` (`--ripple` shifts later lines on `clock.overrun`).
- `clock set mix FILE` & `clock export srt`: pins approved audio (`clock show --takes DIR` flags `clock.changed_file`) and writes subtitles.

What is there already: `rendom clock show` and `rendom scene show`. All values: `rendom help clock`, `rendom guide time`, `rendom guide together`.

## Picture

Run `rendom guide clock --picture` to write `clock.png` from the example above (a strike sheet marking the `lamp.on` and `lamp.off` moments on the timeline).

## Usual mistake

- Editing `time.json` after `clock.json` exists: `clock.json` always wins over `time.json`; change it only with `rendom clock set` or `rendom clock retake`.
- Swapping a longer take without `--dry-run` or `--ripple` (`clock.overrun`): preview with `--dry-run`, then add `--ripple` to push later lines.
