# Sound in the play window

Play a recording in film time and adjust its listening level.

## Example

```sh gpu
rendom play --scene scene.json --at 15f --seconds 1
```

```json expect
{"ok":true,"command":"play","data":{"quality":"fast","film_fps":24.0,"swapchain":true},"next":[]}
```

## Five values

- Save `{"file":"mix.wav"}` in `sound.json` beside the recording. Windows playback uses FFmpeg on PATH for WAV and FLAC.
- Set `film.sound` to `"sound.json"` relative to the scene. The command `rendom play --scene scene.json --sound sound.json` overrides it.
- Press Space to pause. Step with arrows or drag the playhead for a short preview. I and O set loop points.
- Comma halves speed and period doubles it between 0.25× and 4×. Pitch follows speed.
- Press M to mute. Drag Volume below the top controls. The window remembers the level on exit.

Save the JSON or recording again to update playback. An invalid edit keeps the last good version.
Without an output device the picture follows the wall clock. Omit sound to leave the device closed.

## Picture

Run `rendom guide sound --picture` to see the play timeline.

## Usual mistake

- Resolve the recording path relative to the sound JSON, even when running from another directory.
