# Recipe: From Scene to Finished Clip

He says "render this scene and give me the MP4" — render frames, check the sequence, and export a verified clip.

## Example

```sh gpu
rendom scene new --name clip_demo --by anna
rendom scene add keep class=tower size=[8,8,18] on=ground --by anna
rendom render draft --range 0f..4f --out out/draft
rendom film check --scene scene.json --dir out/draft
rendom export clip --scene scene.json --dir out/draft --out out/clip.mp4
```

```json expect
{"ok": true, "command": "export clip", "data": {"clip": "out/clip.mp4", "clip_json": "out/clip.json"}}
```

## Five values

- "Preview the whole range fast": `rendom render fast --range 0f..48f --video out/fast.mp4` or `rendom render draft --out out/draft`.
- "Render final frames": `rendom render final --range 0f..48f --out out/final` (rerun the same command to resume missing/stale frames).
- "Check progress": `rendom job status --out out/final` reports finished, missing, and stale frames without touching files.
- "Verify before encoding": `rendom film check --scene scene.json --dir out/final` catches missing frames, exposure shifts, and jumps.
- "Encode with BT.709 metadata": `rendom export clip --scene scene.json --dir out/final --out out/clip.mp4` automatically includes scene cues and writes checked `clip.json` beside it.

All qualities, codecs, and resume flags: `rendom guide rendering`, `rendom guide looking`, `rendom help export clip`.

## Picture

Run `rendom guide clip --picture` to write `clip.png` from the example above (a rendered frame from the verified clip sequence).

## Usual mistake

- Deleting `out/final` after an interruption instead of re-running `rendom render final`, or encoding before `rendom film check`.
