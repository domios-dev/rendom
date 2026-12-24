# Rendering and Qualities

Preview and final renders use the **same `scene.json`**. Quality is chosen on the command line with `--quality`, never written inside the scene file.

## List available qualities from the binary

```sh
rendom guide list qualities --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "qualities", "items": [{"name": "draft"}]}}
```

Run `rendom guide list qualities` for one line per preset, or `rendom guide list qualities draft` for details.
- `draft` (default): half size (`540x960`), `32` samples, fast 8-bit PNG — for quick visual checks.
- `final`: full size (`1080x1920`), `32` samples, 16-bit PNG — for full film sequences.
- `look`: full size (`1080x1920`), `64` samples, 16-bit PNG — for high-sample hero stills.

## The five quality fields

Only five settings may differ between quality presets:
1. `size`: `[width, height]` in pixels. Must match the aspect ratio of `scene.frame` (`width * frame_h == height * frame_w`), or `rendom frame` refuses with `quality.wrong_shape` (exit 6). All current presets are 9:16.
2. `samples`: samples per pixel. Sample `k` is identical at any sample count, so lower sample counts use the first samples of higher ones.
3. `half_size`: pass names drawn at half size and upscaled.
4. `denoise`: boolean switch for denoising.
5. `file`: output format (`png8_fast` or `png16_small` in current presets; all write `.png`).

Everything else — objects, geometry, camera, lights, materials, seed — stays identical in `scene.json`.

## Output files, finish, and checks

- Default output path when `--out` is omitted: `out/f_NNNNN.png` (for example `out/f_00022.png`). Missing parent folders are created automatically.
- `--out` extension must match the preset's file format (`.png` for all current presets), or `rendom frame` fails with `cli.usage` (exit 2).
- PNG output runs through the `picture.finish` tone curve, bloom, and grain before sRGB encoding (tune with a `picture.finish` look).
- Writes are atomic and checked twice: in memory (`check.frame_nan_or_inf`, exit 6) and on disk after writing.
- Rendering is deterministic: same scene, time, quality, and GPU driver produce bit-for-bit identical PNGs.

## Checking `--quality` errors without the GPU

```sh fail=2
rendom frame --scene scene.json --at 0f --quality unknown_preset
```

```json expect
{"ok": false, "command": "frame", "error": {"code": "quality.unknown"}}
```

Next: `rendom guide errors`, `rendom help frame`.
