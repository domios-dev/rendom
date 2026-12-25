# Rendering, Resuming, and Exporting a Film

Preview and final renders use the **same `scene.json`**. Quality is chosen on the command line, never written inside the scene file.

## List available qualities

```sh
rendom guide list qualities --json
```

```json expect
{"ok": true, "command": "guide list", "data": {"kind": "qualities", "items": [{"name": "draft"}]}}
```

Run `rendom guide list qualities` (or `rendom guide list qualities draft`) for exact dimensions and samples:
- `draft` (default for `frame`): half size (`540x960`), `32` samples, fast 8-bit PNG — for fast checks and moving drafts.
- `final`: full size (`1080x1920`), `32` samples, 16-bit PNG — for full film sequences.
- `look`: full size (`1080x1920`), `64` samples, 16-bit PNG — for high-sample hero stills.

## From scene to video clip

1. **Check the machine:** `rendom doctor` checks GPU, driver, ffmpeg/ffprobe, free disk space, and other GPU users.
2. **Dry-run a sequence:** `rendom render draft --scene scene.json --range 0f..24f --out out/draft --dry-run` checks scene and times, and names the frames that are up to date, out of date and missing. It needs no card and writes nothing.
3. **Render or resume:** `rendom render draft --scene scene.json --out out/draft [--mode gentle] [--order coarse]`
   - Use `--mode gentle` when sharing the GPU with interactive work; `--order coarse` renders spread-out frames first.
   - **Resume:** the same command again, after a stop or a change, draws only what is missing or out of date. A changed strike makes the frames old that show it; a changed scene, shader or quality makes all old.
   - **Watch:** `rendom job status --out out/draft` tells progress, time left, and the same three lists.
4. **Verify frames:** `rendom film check --scene scene.json --dir out/draft` checks completeness, exposure, still stretches, and brightness jumps.
5. **Export clip:** `rendom export clip --scene scene.json --dir out/draft --out out/draft/clip.mp4 [--codec h264|h265|prores] [--crf 18]` encodes constant-frame-rate BT.709 video, verifies it with `ffprobe`, and writes `clip.json` beside it.

## Several scenes with one time file

Pass `--time path/to/clock.json` (or a plain `time.json`) to `rendom frame`, `rendom render draft`, `rendom film check`, and `rendom export clip` so multiple scene files share one timeline and strike table. Give each scene its own `--out` directory (each scene also gets its own default job queue under `<out>/.jobs/<scene>_<hash>`).

## Quality rules and checks

- Only five fields may differ by quality: `size` (must match `scene.frame` 9:16 ratio or `quality.wrong_shape`), `samples`, `half_size`, `denoise`, and `file`.
- Every frame is checked before and after it is written.

## Checking `--quality` errors without the GPU

```sh fail=2
rendom frame --scene scene.json --at 0f --quality unknown_preset
```

```json expect
{"ok": false, "command": "frame", "error": {"code": "quality.unknown"}}
```

Next: `rendom guide looking`, `rendom guide errors`, `rendom help render draft`.
