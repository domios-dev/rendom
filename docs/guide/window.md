# Recipe: Show a Moment in the Window

He says "show me the hit in my window and loop it" — open `rendom play` at the moment and steer it live.

## Example

```sh gpu
rendom scene new --name window_demo --by anna
rendom scene add keep class=tower size=[8,8,18] on=ground --by anna
rendom clock set hit --at 1.0 --by anna
rendom play --scene scene.json --at hit --seconds 1
```

```json expect
{"ok": true, "command": "play", "data": {"quality": "fast", "swapchain": true}}
```

## Five values

- "Open at the strike": `rendom play --scene scene.json --at hit --paused` (add `--shot NAME` for one shot).
- "Jump or step live": `rendom play show --at hit+0.2 --paused`, or `--step -1` to step one frame back.
- "Loop that stretch": `rendom play show --at 1.0 --loop 0.5..1.5 --play` and `--visible 0.5..1.5` to zoom the ruler.
- "Inspect a thing or wireframe": `rendom play show --focus keep --view wire --note "check edge"`; return with `--camera film --view film`.
- "Check state or save a still": `rendom play state` reports frame and cache; `rendom play picture --out seen.png` saves it.

Full shortcuts, view modes, and cache limits: `rendom guide play`, `rendom guide cache`, `rendom help play`.

## Picture

Run `rendom guide window --picture` to write `window.png` from the example above (the tower scene framed for live playback).

## Usual mistake

- Sending `rendom play show` with no window open (`play.control`): start `rendom play` first or pass matching `--port`.
