# Play a scene

Watch the scene in film time and see file saves in the same window.

## Example

```sh gpu
rendom play --scene scene.json --at 15f --seconds 1
```

```json expect
{"ok":true,"command":"play","data":{"quality":"fast","film_fps":24.0,"swapchain":true},"next":[]}
```

## Five values

- Drag to scrub. Space plays or pauses. Left and Right step one frame. Up and Down step one second.
- Home and End go to the ends of the range. I and O set inclusive loop edges. Hold Shift to clear each edge.
- Brackets jump between cuts. F fills the screen. H hides or shows the timeline. ? shows help. Q and Esc close.
- `--paused` holds the first frame. Use `--at 12.5s` or `--at 300f` for the start and `--shot NAME` for one cut.
- `--tell '{}'` asks for the displayed frame. `--tell '{"at":"300f","paused":true,"loop":"290f..310f"}'` changes it. Match `--port` for an extra window.

Choose Quality and Resolution in the bar. 1:1 shows the picture's own pixels.
Drag the picture in 1:1 to pan. Final plays with a faster preview and shows its actual quality.
The timeline hides after two seconds without mouse movement during playback.
A diamond marks a final-quality preview after a paused save. `"loop":"clear"` clears both loop edges.
The control socket stays on this machine and returns one JSON line per request.

## Picture

Run `rendom guide play --picture` to write the timeline picture.

## Usual mistake

- If the picture stays still after a save, read the error in the window and fix the named file.
