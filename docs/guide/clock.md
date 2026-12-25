# The Clock: Voice, Words, Strikes

`clock.json` beside the scene is the time of the film. Only the commands here write it. Strikes hang on spoken words, so a new take of the voice moves the picture.

## Example: a clock without a voice

```sh
rendom clock set end 5 --by anna
rendom clock set light.on --at 0.8 --by anna
rendom clock set light.off --at light.on+2 --by anna
rendom clock show
```

```json expect
{"ok": true, "command": "clock show", "data": {"end": {"frames": 120, "seconds": 5.0}, "strikes": [{"name": "light.off", "seconds": 2.8, "bound": false}]}}
```

- `rendom clock set end 5` makes the clock where there is none. It takes over rate and strikes of a `time.json`, which is not read any more.
- In the scene, times are strikes: `"from": "light.on"`, `"at": "tower.hit+0.2"`.
- `rendom clock set light.on --remove` takes one away.

## Read the voice

`rendom clock import lines.json takes --by anna`, with the lines as `[[start in seconds, id, text], ...]`:

```json
[[0.3, "a01", "Hello there."], [2.0, "a02", "One tall tower."]]
```

The folder has two files for each line, the sound `a01_t1.wav` (or `.mp3`) and the times of its letters `a01_t1.json`:

```json
{"characters": ["H", "i"], "character_start_times_seconds": [0.0, 0.1], "character_end_times_seconds": [0.1, 0.2]}
```

## Hang a strike on words

- `rendom clock set tower.hit --on "a02:tall tower" --add 0.2 --by anna`: where the words begin, and 0.2 s later.
- `--edge end`: where they end. `--nth 2`: the second time they are spoken.
- `rendom clock set a02 --start 2.4 --by anna` moves a line, with all strikes on it.

## A new take

`rendom clock retake a02 takes/a02_t2 --by anna --dry-run` tells first what it would do: `bound_strikes` with old and new frame, `fixed_strike_notices` for those that stay. If the take runs into the next line (`clock.overrun`), `--ripple` moves all later lines.

`frames_out_of_date` names the frames that a new time changes; the others stay as they are. `scene_faults`: what does not fit the scene now.

## For sound and cut

- `rendom clock set mix mix.wav --by anna` pins the approved sound. `rendom clock show --takes takes` says if a file has changed (`clock.changed_file`).
- `rendom clock export srt` writes subtitles.

Next: `rendom guide time`, `rendom guide together`.
