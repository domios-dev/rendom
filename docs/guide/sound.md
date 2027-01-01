# Sound in the play window

Play a recording in film time and adjust its listening level.

## Example

From an empty folder, make a scene and a short test tone. FFmpeg must be on PATH.

```sh gpu
rendom scene new --name sound_demo --by demo
rendom scene add keep class=tower size=[8,8,18] on=ground --by demo
ffmpeg -nostdin -loglevel error -f lavfi -i "sine=frequency=440:duration=2" -af "volume=0.15" tone.wav
rendom play --scene scene.json --sound tone.wav --samples 1 --seconds 1 --port 49746
```

```json expect
{"ok":true,"command":"play","data":{"quality":"fast","film_fps":24.0,"swapchain":true},"next":[]}
```

## Five values

- Pass the finished WAV or FLAC with `--sound FILE`. You can also pass a JSON file containing `{"file":"mix.wav"}` and keep the mix beside it.
- Press Space to pause. Step with arrows or drag the playhead for a short preview. I and O set loop points.
- Comma halves speed and period doubles it between 0.25× and 4×. Pitch follows speed.
- Press M to mute. Drag Volume below the top controls to change your listening level. The window remembers the level on exit.
- Run `rendom play state --port 49746` for picture age, longest freeze, dropped pictures, and audio gaps.

Save the JSON or recording again to update playback. An invalid edit keeps the last good version.
Without an output device the picture follows the wall clock. Omit sound to leave the device closed.

## Picture

Run `rendom guide sound --picture` to see the example scene.

## Usual mistake

- Resolve the recording path relative to the sound JSON, even when running from another directory.
