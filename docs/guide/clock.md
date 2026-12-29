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

- `clock set end N` / `NAME --at T`: writes `clock.json` (24 fps) or places a fixed strike (`--at lamp.on+1` is not tied).
- `clock import LINES TAKES`: loads `[[start_s, id, text]]` with `<id>_t1.wav` and `<id>_t1.json` letter timings.
- `clock set NAME --on "id:words"`: binds a strike to spoken words (`--edge` default `start`, `--add` default `0`, `--nth N`).
- `clock retake b03 takes/b03_t2` (line, file without ending): swaps a take and moves bound strikes (`--ripple` shifts later lines on `clock.overrun`).
- `clock set mix FILE` & `clock export srt`: pins final audio (`clock.changed_file` if altered) and exports subtitles.

If you can hear the audio, bind strikes to what you hear; else use word timings from the audio tool. Names after a dot must start with a letter (`bell.first`). More: `rendom clock show`, `rendom help clock`, `rendom guide time`.

## Picture

Run `rendom guide clock --picture` to write `clock.png` from the example above (timeline strip of the 2-second clock with `lamp.on` at `0.5 s` and `lamp.off` at `1.5 s`).

## Usual mistake

- Editing `time.json` after `clock.json` exists (`clock.json` always wins), or starting a strike segment after a dot with a digit (`bell.1` fails; use `bell.first`).
