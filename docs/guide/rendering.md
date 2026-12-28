# Rendering, Resuming, and Exporting

Render draft previews and full-resolution finals from the same `scene.json`, resume interrupted runs, and export checked MP4 clips.

## Example

```sh gpu
rendom scene new --name film_demo --by anna
rendom table make keep --builtin wall class=tower size=[9,9,18] on=ground with.thick=1 --scene scene.json --by anna
rendom scene set looks.slate.preset wet_slate keep.look slate --by anna
rendom render draft --scene scene.json --range 0f..2f --out out/draft
```

```json expect
{"ok": true, "command": "render draft", "data": {"dry_run": false, "progress": {"done": 2}}}
```

## Five values

- `--quality` on `frame`/`sheet`: `clay` (forms at once), `raw` (with `bands`, one shadow), `draft` (default, 540x960), `look`, `final` (1080x1920); differing in `size`, `samples`, `half_size`, `denoise`, `file`.
- `render clay|raw|draft|look|final --out DIR`: renders or resumes missing/stale frames (`--range` half-open, `0f..4f` or `0..0.5` s; `--samples N` for the whole clip; `--dry-run` plans only).
- `--mode` & `--order`: `--mode` defaults to `full` (`gentle` shares the GPU); `--order` defaults to `sequential` (`coarse` samples spread-out frames first).
- `job status --out DIR` & `doctor`: `job status` reports progress and stale frames; `doctor` checks GPU, ffmpeg, disk, and `engine` version.
- `export clip --scene scene.json --dir DIR --out clip.mp4`: encodes CFR BT.709 (`--codec` default `h264`, `--crf` default `18`), writes `clip.json`.

Watch the exported clip with its sound if you can, else read it as a series (`rendom guide sheets`). More: `rendom scene show`, `rendom guide list qualities`, `rendom help render draft`, `rendom help export clip`.

`render fast` and `render fast_half` use the same raster renderer as Fast in `play` and `serve`. Add `--video clip.mp4` to pipe the finished pictures to MP4. Fast draws lit points in fog and adds their light before bloom. Camera and solids are sampled at shutter open. Moving grains can still streak.

Prepared Fast meshlets are stored in the `meshlets` folder under `RENDOM_CACHE` (by default `%LOCALAPPDATA%/rendom/cache` on Windows). Builds share entries for the same mesh content, moment, preparation version and meshopt version. When a new entry would put the folder above 2 GB, the oldest written meshlet entries are removed first. Set `RENDOM_MESHLET_CACHE_BYTES` to use a different byte limit. A value of zero disables reuse and removes cached meshlets when Fast prepares them.

Fast omits mirror reflections (including grains in water), transmission through glass, surface depth of field, multiple light bounces and `film.picture`. Mirror-only objects and film distance fields are invisible to the camera. Fast draws bounds for bounded distance shapes, letters, copied models and convex pieces that lack raster meshes. The render answer reports these limits. Use `final` for their full treatment.

## Picture

Run `rendom guide rendering --picture` to write `rendering.png` from the example above (the first draft frame rendered by `rendom render draft`).

## Usual mistake

- Passing an unknown quality (`quality.unknown`) or non-9:16 `scene.frame` (`quality.wrong_shape`), or deleting `out/draft` instead of resuming in place.
