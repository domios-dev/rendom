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
Click an object to pick it; 1 moves, 2 rotates around Z, 3 scales (Shift fine, Ctrl snap). Ctrl+Z undoes, Ctrl+Shift+Z redoes, Ctrl+S saves `NAME.edits.json` beside the scene (`rendom scene apply` applies it).
Edit flags on `rendom play show`: `--choose NAME`, `--tool MODE`, `--move X,Y,Z`, `--turn DEG`, `--size FACTOR[:AXIS]`, `--undo`, `--redo`, `--save`.
Hover the ruler while paused for a preview (`--cache stop|start`). `--tell` takes the same JSON locally.

## Kept frames

`rendom play state` reports frames, bytes and limits for card images, memory, disk and previews,
separating compact 8-bit showing forms from exact full forms. During playback and scrubbing in Fit,
the window plays 8-bit display-sized showing forms (~8 MB at 1080p, ~1.9 GB for 227 frames) built
with the card's own linear display blit. Standing still or 1:1 replaces the showing form with the
exact full form without a jump. Saves dim old frames until matching work arrives, and undo reuses
a previous frame when its render identity matches again.

- `rendom cache show [--scene FILE] [--older DAYS]` counts entries kept on disk.
- `rendom cache clear [--scene FILE] [--older DAYS]` clears those disk entries.
- `rendom cache limit [--disk GB] [--memory GB] [--path DIR]` shows limits or saves settings for the next launch.

Memory defaults to a quarter of available physical RAM and evicts distant full forms before any
showing form. Disk defaults to 20 GB (keeping showing forms of the whole shot always and full forms
while space lasts) and stops writing before free space falls below 40 GB. The frames lie in
the user's own settings folder. Put them on a roomier drive with an absolute path:
`rendom cache limit --path` or `RENDOM_FRAME_CACHE_DIR`. `RENDOM_FRAME_CACHE_MEMORY_BYTES` and
`RENDOM_FRAME_CACHE_DISK_BYTES` override the saved limits.

A PNG16 sequence rendered with `rendom render final` can populate the film-view cache.
The render command still runs its sequence and output checks when producing final files.

## Picture

Run `rendom guide play --picture` to write the timeline picture.

## Usual mistake

- If the picture stays still after a save, read the error in the window and fix the named file.
