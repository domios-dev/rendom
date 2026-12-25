# Rendering, Resuming, and Exporting

Render draft previews and full-resolution finals from the same `scene.json`, resume interrupted runs, and export checked MP4 clips.

## Example

```sh
rendom scene new --name film_demo --by anna
rendom clock set end 1 --by anna
rendom scene add keep class=tower size=[10,10,20] on=ground --by anna
rendom render draft --scene scene.json --range 0f..4f --out out/draft --dry-run
```

```json expect
{"ok": true, "command": "render draft", "data": {"dry_run": true, "frame_count": 4}}
```

## Five values

- `--quality` (default `draft`): `draft` (540x960, 32 samples, 8-bit PNG), `look` (1080x1920, 64 samples, 16-bit PNG), `final` (1080x1920, 32 samples, 16-bit PNG); only `size`, `samples`, `half_size`, `denoise`, and `file` vary by quality.
- `render draft|look|final --out DIR`: renders or resumes — re-running draws only missing or out-of-date frames (including frames from another engine version; `--dry-run` plans without touching the GPU).
- `--mode` & `--order`: `--mode gentle` shares the GPU smoothly with interactive work (default normal); `--order coarse` draws spread-out frames first (default sequential).
- `job status --out DIR` & `doctor`: `job status` shows progress and out-of-date counts; `doctor` checks GPU, ffmpeg, `ffprobe`, free disk space, and the `engine` version.
- `export clip --scene scene.json --dir DIR --out clip.mp4`: encodes CFR BT.709 video (`--codec h264` default, or `h265`/`prores`, `--crf 18`), verifies with `ffprobe`, and writes `clip.json` (`--time FILE` shares one clock across scenes).

What is there already: `rendom scene show`. All values: `rendom guide list qualities`, `rendom help render draft`, `rendom help export clip`.

## Picture

Run `rendom guide rendering --picture` to write `rendering.png` from the example above (a draft frame rendered from the 1-second film).

## Usual mistake

- Passing an unknown quality (`quality.unknown`) or a non-9:16 `scene.frame` (`quality.wrong_shape`): check `rendom guide list qualities`.
- Deleting `out/draft` to redraw after an edit, or switching engine binaries mid-film: re-run `rendom render draft` on the same folder (keep the same `engine` version from `rendom doctor` to avoid redrawing everything).
