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
“Switch view mode” → `rendom play show --view wire` (`film`, `clay`, `wire`, `depth`, `normals`, `light`)\
“Back to the film camera” → `rendom play show --camera film`\
“Zoom in on that moment” → `rendom play show --visible 14s..16s`\
“Save this picture” → `rendom play picture --out seen.png`

Click an object to pick it; 1 moves, 2 rotates around Z, 3 scales (Shift fine, Ctrl snap). Unsaved steps auto-save to `NAME.edits.json` beside the scene for crash recovery; Ctrl+S writes a revision into the scene as author `owner` (merging per value with other authors) and removes the draft. Ctrl+Z undoes and Ctrl+Shift+Z redoes only this session's `owner` steps, one step at a time even across a save. If another author overwrites a value later, click **Mine again** (or run `rendom play show --mine-again`) to restore yours.
Edit flags on `rendom play show`: `--choose NAME`, `--tool MODE`, `--move X,Y,Z`, `--turn DEG[:x|y|z]` (default `z`), `--size FACTOR[:AXIS]`, `--undo`, `--redo`, `--save`, `--mine-again [FIELD]`, `--apply-legacy`.
Running jobs (local bakes, renders, shader builds, and farm jobs) appear in one quiet line at the bottom left and under `"jobs"` in `rendom play state`; click the chevron (or run `--jobs on|off`) to open the Jobs list, `--job-first ID` to put a queued job first in line, or `--job-stop ID|all` to stop it.
Ctrl+C copies the camera; hover the paused ruler for a preview (`--cache stop|start`); match `--port` for another window; `--tell` takes JSON locally. Kept frames and cache limits: `rendom guide cache`.

## Picture

Run `rendom guide play --picture` to write the timeline picture.

## Usual mistake

- If the picture stays still after a save, read the error in the window and fix the named file.
