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
- I and O set loop edges. Shift clears the edge. Brackets jump between cuts. Home and End go to the ends.
- C switches camera. Hold the right mouse button to look. WASD moves. Q and E change height. Wheel changes speed.
- F focuses on the pointer. F11 fills the screen. Esc leaves the menu, fullscreen or free camera. Close with the cross or Alt+F4.
- Quality, Resolution and 1:1 sit under the picture. H hides or shows the timeline. ? shows help. T shows details.

**He says → you type**

“What am I looking at?” → `rendom play state`  
“Hold at the hit” → `rendom play show --at box.hit+0.2 --paused`  
“Play this moment in a loop” → `rendom play show --at 15s --loop 14s..16s --play`  
“Go one frame back” → `rendom play show --step -1`  
“Show the lantern” → `rendom play show --focus lantern --note "coat slips here"`  
“Back to the film camera” → `rendom play show --camera film`  
“Save this picture” → `rendom play picture --out seen.png`

Ctrl+C copies the camera key. Match `--port` for another window.
`--tell` takes the same actions as one JSON object. The socket stays on this machine.

## Picture

Run `rendom guide play --picture` to write the timeline picture.

## Usual mistake

- If the picture stays still after a save, read the error in the window and fix the named file.
