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

- Drag to scrub. Space plays or pauses. Left and Right stop and step one frame. Up and Down step one second.
- Wheel zooms the ruler. Shift+wheel pans. + and - zoom around the playhead. Press `;` or double-click the navigator to fit.
- I and O set loop edges. Drag the edges to move them. Shift clears one. Brackets jump between cuts.
- C switches camera. Right-drag looks. WASD moves. Q and E change height. Wheel over the picture changes speed. F focuses.
- F11 fills the screen. Esc backs out. Close with the cross or Alt+F4. ? shows help. T shows details.

**He says → you type**

“What am I looking at?” → `rendom play state`\
“Hold at the hit” → `rendom play show --at box.hit+0.2 --paused`\
“Play this moment in a loop” → `rendom play show --at 15s --loop 14s..16s --play`\
“Go one frame back” → `rendom play show --step -1`\
“Show the lantern” → `rendom play show --focus lantern --note "coat slips here"`\
“Back to the film camera” → `rendom play show --camera film`\
“Zoom in on that moment” → `rendom play show --visible 14s..16s`\
“Save this picture” → `rendom play picture --out seen.png`

Ctrl+C copies the camera key. Match `--port` for another window.
Click an object to select it. Press 1 to move, 2 to rotate around Z, or 3 to scale. Shift makes a finer drag and Ctrl snaps it.
Ctrl+Z undoes and Ctrl+Shift+Z redoes. Ctrl+S writes the edits next to the scene and Play reapplies them on reopen.
Use `rendom play show --choose lantern --move 0.1,0,0` to move it 10 cm along X.
Other edit flags are `--turn DEGREES`, `--size FACTOR[:AXIS]`, `--undo`, `--redo` and `--save`.
Use `rendom scene apply NAME.edits.json --scene COPY` to apply the edits to a scene copy.
While paused, hover over the ruler for a preview. Use `rendom play show --cache stop` or `--cache start`.
`--tell` takes the same actions as one JSON object. The socket stays on this machine.

## Picture

Run `rendom guide play --picture` to write the timeline picture.

## Usual mistake

- If the picture stays still after a save, read the error in the window and fix the named file.
