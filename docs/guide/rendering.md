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
- `render clay|raw|draft|look|final|fast|fast_half --out DIR`: renders or resumes missing/stale frames (`--range`, `--samples N`, `--dry-run`).
- `--mode` & `--order`: `--mode` defaults to `full` (`gentle` shares the GPU); `--order` defaults to `sequential` (`coarse` samples spread-out frames first).
- `job status --out DIR` & `doctor`: `job status` reports progress and stale frames; `doctor` checks GPU, ffmpeg, disk, and `engine` version.
- `export clip --scene scene.json --dir DIR --out clip.mp4`: encodes CFR BT.709 (`--codec` default `h264`, `--crf` default `18`), writes `clip.json`.

Preset sizes turn to the shape of `scene.frame`. The graphics card may be busy; a cold first render takes about 15 s (printing `compiling shaders done/total` on stderr every 3 s), any scene switch takes about a second, and per-card driver caches stay on disk. Watch the exported clip with its sound if you can, else read it as a series (`rendom guide sheets`). More: `rendom guide list qualities`, `rendom help render draft`, `rendom help export clip`.

`render fast` and `render fast_half` share the raster renderer of `play` and `serve`; add `--video clip.mp4` to write the MP4 with any scene cues mixed in automatically. Fast draws lit points in fog and adds their light before bloom; camera and solids sample at shutter open while moving grains still streak. Fast caches prepared meshlets under `RENDOM_CACHE/meshlets` (2 GB limit; set `RENDOM_MESHLET_CACHE_BYTES=0` to disable disk caching). To keep scratch files on another drive set `RENDOM_CACHE`, `TEMP` and `TMP` before starting.

Fast runs `film.picture` looks (including `gouache`) and volumetric air. Under `"film": {"rules": 2}`, its mirrors can see geometry beyond the camera and objects marked to appear only in reflections. New scenes started with `scene new --name` use rules 2. A scene without `film.rules` uses the original Fast shading. Use `final` for surface depth of field, multiple light bounces, and full distance-field rendering.

Fast traces one reflected segment. Use Final for a mirror seen in another mirror or through clear glass. Along the reflected segment, Fast evaluates even fog and small-lamp halos. Patchy fog and local volumes use the camera-path effects in Fast.

For interiors lit by their own lamps, add a `light_zones` entry for the room and run `rendom bake light`. The zone gives directly seen and reflected surfaces the same baked room light and reduces mottling from live diffuse bounce.

Fast can skip camera draws behind opaque geometry when enough work is likely to be hidden. Set `RENDOM_HIDDEN=off` to compare. `rendom frame --quality fast --view hidden` marks rejected screen bounds in orange for mesh draws, blue for copy cells, yellow for individual copies and green for foliage. `rendom speed --quality fast` reports the corresponding counts for its sampled frames.

## Picture

Run `rendom guide rendering --picture` to write `rendering.png` from the example above (the first draft frame rendered by `rendom render draft`).

## Usual mistake

- Passing an unknown quality (`quality.unknown`), forcing a size of another shape than `scene.frame` (`quality.wrong_shape`), or deleting `out/draft` instead of resuming in place.
