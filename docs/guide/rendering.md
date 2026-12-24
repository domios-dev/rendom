# Rendering and Qualities

Preview and final renders use the **same `scene.json`**. Quality is chosen on the command line with `--quality`, never written inside the scene file.

## List available qualities from the binary

```sh
rendom guide list qualities --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "qualities", "items": []}}
```

Run `rendom guide list qualities` (plain text) to see each preset's resolution, sample count, and file format.

## The five quality fields

Only five settings may differ between quality presets:
1. `size`: `[width, height]` in pixels. Must match the aspect ratio of `scene.frame` (`width * frame_h == height * frame_w`), or `rendom frame` refuses with `quality.wrong_shape` (exit 6).
2. `samples`: samples per pixel (for anti-aliasing, motion blur, and depth of field). Sample `k` is identical at any sample count, so lower quality uses the first samples of higher quality.
3. `half_size`: pass names drawn at half size and upscaled.
4. `denoise`: boolean switch for denoising.
5. `file`: output format (`png8_fast`, `png16_small`, or `exr`).

Everything else — objects, geometry, camera, lights, materials, seed — stays identical in `scene.json`.

## Output files and checks

- Default output path when `--out` is omitted: `out/f_NNNNN.<ext>` (for example `out/f_00022.png`).
- When `--out` is given, its extension must match the quality format (`.png` for PNG presets, `.exr` for EXR), or `rendom frame` fails with `cli.usage` (exit 2).
- Parent directories are created automatically.
- Writes are atomic and checked twice:
  1. In memory before encoding: NaN or infinity pixels fail with `check.frame_nan_or_inf` (exit 6), and no file is written.
  2. On disk after writing: verifies readable image, expected dimensions, and metadata.
- Rendering is deterministic: the same scene, time, quality, and GPU driver produce bit-for-bit identical PNGs across separate processes.

## Checking `--quality` errors without the GPU

```sh fail=2
rendom frame --scene tests/fixtures/first/scene.json --at 0f --quality unknown_preset
```

```json expect
{"ok": false, "command": "frame", "error": {"code": "quality.unknown"}}
```

Next: `rendom guide errors`, `rendom help frame`.
