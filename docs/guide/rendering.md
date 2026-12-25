# Rendering, Resuming, and Exporting

Render draft previews and full-resolution finals from the same `scene.json`, resume interrupted runs, and export checked MP4 clips.

## Example

```sh gpu
rendom scene new --name film_demo --by anna
rendom clock set end 1 --by anna
rendom table make keep --builtin wall class=tower size=[9,9,18] on=ground with.thick=1 --scene scene.json --by anna
rendom scene set looks.slate.preset wet_slate keep.look slate --by anna
rendom render draft --scene scene.json --range 0f..2f --out out/draft
```

```json expect
{"ok": true, "command": "render draft", "data": {"dry_run": false, "progress": {"done": 2}}}
```

## Five values

- `--quality` (default `draft`): `draft` (540x960, 32 spp, 8-bit), `look` (1080x1920, 64 spp, 16-bit), `final` (1080x1920, 32 spp, 16-bit); only `size`, `samples`, `half_size`, `denoise`, `file` differ.
- `render draft|look|final --out DIR`: renders or resumes only missing/stale frames (`--range 0f..4f` is half-open: frames `0..3`; `--dry-run` plans on CPU).
- `--mode` & `--order`: `--mode` defaults to `full` (`gentle` shares the GPU); `--order` defaults to `sequential` (`coarse` samples spread-out frames first).
- `job status --out DIR` & `doctor`: `job status` reports progress and stale frames; `doctor` checks GPU, ffmpeg, disk, and `engine` version.
- `export clip --scene scene.json --dir DIR --out clip.mp4`: encodes CFR BT.709 (`--codec` default `h264`, `--crf` default `18`), writes `clip.json`.

What is there already: `rendom scene show`. All values: `rendom guide list qualities`, `rendom help render draft`, `rendom help export clip`.

## Picture

Run `rendom guide rendering --picture` to write `rendering.png` from the example above (the first draft frame rendered by `rendom render draft`).

## Usual mistake

- Passing an unknown quality (`quality.unknown`) or non-9:16 `frame` (`quality.wrong_shape`), or deleting `out/draft` instead of resuming in place.
