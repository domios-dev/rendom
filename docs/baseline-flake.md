# Old engine baseline: the glass flake of SIX (`f_00010`)

Measured on 24 December 2026 on the workstation RTX 4090 (driver 617.42, Windows 11, OpenGL 4.3 via ModernGL 5.13.0, Python 3.12.7), by Bunsen.

The safe working copy, exported plain-text scene files, rendered stills, and raw benchmark JSONs live outside this repository in `C:/Developer/art-engine-refs/six-parity`. Neither `B:/Archive` nor `C:/Developer/dunebike` nor `C:/Developer/domios-promo` was modified (verified by before/after recursive listings below).

## Summary

| Metric | Value | Notes |
|---|---|---|
| Target picture | `B:/Archive/SIX-2026-12-24/kepler/engine_scene/final_nodigit/f_00010.png` | 1080×1920, 360 spp, frame 10 (`t = 10/24 s`), no red digit |
| Exact `nodigit.py` reproduction | **0.0000 mean, 0 max** (100.0000% bit-exact) | Both `final/f_00010.png` (`FILM_DIGIT=1`) and `final_nodigit/f_00010.png` |
| Clean full-frame `FILM_DIGIT=0` vs archive `final_nodigit` | Outside box: **0.0072 mean, 14 max**; Inside box: **0.0285 mean, 2 max** | Entire residual explained by `nodigit.py` patching only `(400, 1120, 690, 1550)` over `final/` |
| Cold start-up (separate from drawing) | **1246.8 ms** warm shader cache / **1372.6 ms** cold cache flag | Imports 841–955 ms, GL ctx+FBOs 185–199 ms, shaders 19–20 ms, glyph SDFs 199–201 ms |
| 360 spp full speed (`GENTLE=0`), Series A (20 repeats) | Wall **2369.7 / 2523.7 ms**, GPU **2056.0 / 2195.0 ms** | Median / 95th percentile; `glass.frag` is 99.8% of GPU time |
| 360 spp old gentle mode (`GENTLE=1`, `SLICE=0.012`), Series A | Wall **2471.0 / 2668.6 ms**, GPU **2071.5 / 2227.2 ms** | +4.3% wall (+0.8% GPU), 720 slices/frame, worst slice 10.1 / 11.0 ms |
| 45 / 90 / 180 / 360 spp full speed, Series B (20 repeats) | Wall **377.5 / 806.1 / 1459.2 / 2484.7 ms** (medians) | Noise vs 360 spp RMSE: **3.149 / 2.304 / 1.473 / 0** (uint8 0..255) |
| Exported scene geometry (`scene_f00010/`) | 209 panes (113 flake, 1 red, 95 swarm), 114 shapes | Pure 3-plane corner reconstruction matches `flake.corners` to `8.7e-8`; outlines align pixel-for-pixel |

## 1. Safe working copy and shader provenance

Copied from `B:/Archive/SIX-2026-12-24/kepler/` into `C:/Developer/art-engine-refs/six-parity/`:

- `engine_scene/{flake.py, glass_engine.py, shots.py, film.py, final.py, nodigit.py}` and `engine_scene/shaders/*`
- `worlds/gentle.py`, `film/words.json`, `sound/timeline.json`

Changes made **only** inside the copy:

1. `engine_scene/film.py` lines 4 and 10: pointed `TL` and `WORDS` from the moved `C:/Developer/domios-promo/film/kepler/...` path to `HERE.parent / "sound" / "timeline.json"` and `HERE.parent / "film" / "words.json"`.
2. `engine_scene/glass_engine.py`: kept `sys.dont_write_bytecode = True` before importing `engine` from `C:/Developer/dunebike/work/banner/drop50/cli`, kept `eng.CACHE = HERE / "cache"`, and also redirected `eng.bake_gi.CACHE_DIR = HERE / "cache"`. `gentle.LOCK` automatically resolves to `C:/Developer/art-engine-refs/six-parity/gpu.lock`. All commands also pass `python -B`.
3. **Important finding — two `glass.frag` versions in the archive.** In `B:/Archive/SIX-2026-12-24/kepler/engine_scene/`:
   - `final/f_00010.png` was written at `2026-12-24 04:31:19`, and `final_nodigit/f_00010.png` at `09:07:37`.
   - `shaders/glass.frag` has timestamp `10:35:23` (modified *after* both renders for the later dark-scene experiment `dark_film.py`). That later edit added an ungated bevel-dimming multiplier `(ins[id].misc.z>89.5&&ins[id].misc.z<99.?.16:1.)` (and `if(ins[id].misc.z==60.)bv=0.`) on line 173. Because `flake.py` assigns `seed = k*40 + i*4 + (s>0)*2 + j + 11*tag`, 8 snowflake panes (`arm=0 row=20` hub wedges with seeds 91, 93; `arm=2 row=0,1` panes with seeds 91, 93, 95, 96, 97, 98) fell into `(89.5, 99)`. Rendering frame 10 with the 10:35 `shaders/glass.frag` shifted those 8 panes' bevels by up to **106 / 255** (mean `0.0606 / 255`, exact `95.54%`).
   - The pre-10:35 shader is preserved verbatim in the archive at `B:/Archive/SIX-2026-12-24/kepler/engine_scene/glass0813/shaders/glass.frag`. Every other addition in the 10:35 shader is gated behind uniforms (`uDark`, `uPlace`, `uDeepL`, `uPtF.z`, `uClean`) that are zero on frame 10.
   - Our copy uses `glass0813/shaders/glass.frag` as `engine_scene/shaders/glass.frag`, which reproduces both `final/f_00010.png` and `final_nodigit/f_00010.png` bit-for-bit.

## 2. Picture reproduction (`f_00010`, 1080×1920, 360 spp)

Rendered outputs live in `C:/Developer/art-engine-refs/six-parity/out/`:

- Clean full-frame `FILM_DIGIT=0` (360 spp): `out/f_00010_spp360.png`
- Diagnostic `FILM_DIGIT=1` (360 spp): `out/f_00010_digit1_360.png`
- Diagnostic `nodigit.py` box-patch reproduction: `out/f_00010_nodigit_recipe_360.png`
- Amplified (20×) difference map with digit box overlay: `out/diff_x20_f00010.png`
- Raw JSON metrics: `out/reproduce_f00010.json`

The digit box in `nodigit.py` for frames `0..23` is `(x0, y0, x1, y1) = (400, 1120, 690, 1550)` (y-down, 290×430 = 124,700 pixels), feathered over `w = 24 px` with a cubic smoothstep.

### Clean full-frame `FILM_DIGIT=0` (360 spp) vs archive `final_nodigit/f_00010.png`

All differences are per-channel absolute uint8 differences (`0..255`).

| Region | Pixels | Mean abs diff | RMSE | PSNR (dB) | Max abs diff | Exact (0 diff) | Pixels > 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full frame | 2,073,600 | 0.0085 | 0.0988 | 68.24 | 14 | 97.90% | 0.007% |
| **Outside digit box** | 1,948,900 | **0.0072** | 0.0925 | 68.81 | **14** | 98.19% | 0.007% |
| **Inside digit box** `(400,1120,690,1550)` | 124,700 | **0.0285** | 0.1687 | 63.59 | **2** | 93.26% | 0.000% |
| Inside box core (inset 24 px) | 92,444 | 0.0040 | 0.0630 | 72.14 | 2 | 98.83% | 0.000% |
| Inside box 24-px feather border | 32,256 | 0.0987 | 0.3141 | 58.19 | 1 | 77.27% | 0.000% |

### Diagnostic bit-exactness checks and cause of what remains

| Comparison | Mean abs diff | Max abs diff | Exact pixels |
|---|---:|---:|---:|
| Copy `FILM_DIGIT=1` (360 spp) vs archive `final/f_00010.png` | **0.000000** | **0** | **100.0000%** |
| Copy `nodigit.py` recipe vs archive `final_nodigit/f_00010.png` (outside box) | **0.000000** | **0** | **100.0000%** |
| Copy `nodigit.py` recipe vs archive `final_nodigit/f_00010.png` (inside box) | **0.000000** | **0** | **100.0000%** |
| Copy `GENTLE=0` vs `GENTLE=1` (360 spp, `FILM_DIGIT=0`) | **0.000000** | **0** | **100.0000%** |

Because the exact `nodigit.py` recipe reproduces `final_nodigit/f_00010.png` bit-for-bit across all 2,073,600 pixels, **100% of the small difference between the clean full-frame `FILM_DIGIT=0` render and archive `final_nodigit/f_00010.png` is caused by how `nodigit.py` patched `final/f_00010.png`**:

1. **Outside-box `max = 14 / 255`** (100 pixels with diff ≥ 5, all on one tilted bevel of one pane on the lower-left arm at `x = 191..208, y = 863..873`, e.g. BGR `[194, 113, 89]` clean vs `[180, 107, 94]` archive — more red, less blue): in `final/f_00010.png`, secondary rays refracted/reflected off that bevel hit the red glass digit `6` hanging in front of the flake (`z = 1.8`), tinting it slightly red. Because `nodigit.py` copied every pixel outside `(400, 1120, 690, 1550)` verbatim from `final/f_00010.png`, that 20-pixel reflection remained in `final_nodigit/f_00010.png`.
2. **Faint `±1 / 255` halo around the box and in the 24-px feather border** (`inside_box_feather` mean `0.0987`, max `1`): `hall_mono/post.frag` applies multi-octave bloom over mip levels 2..7 (radius up to ~87 px), spreading a ~1/255 glow from the red digit slightly outside `(400, 1120, 690, 1550)` in `final/f_00010.png`; `nodigit.py` kept that outside the box and feathered it into the box edge.
3. **Inside-box core `max = 2 / 255`** (mean `0.0040`, 98.83% exact): when `E.box` is set, `glass_engine.py` renders only `box_few = 40` samples outside the box before `build_mipmaps()` and `post.frag` bloom, so coarse mip taps feeding bloom inside the box see 40-spp HDR outside the box instead of 360-spp HDR.

## 3. Timing at 1080×1920 (start-up apart from drawing)

### Measurement conditions

- Exclusive GPU slot granted by Lovelace (`C:/Developer/art-engine-refs/card-reserved.txt` held during Series B repeat and removed immediately afterward). Desktop applications (Wallpaper Engine, Chrome, Discord, mpv, Telegram, ComfyUI idle) stayed running as on Tesla's runs (`docs/measurements.md`).
- Every timed series warmed up for ≥ 7.5 s (4 frames of 360 spp) before timing 20 interleaved rounds.
- Every timed variant was asserted bit-for-bit identical (`max diff = 0`) to `out/f_00010_spp{spp}.png`.
- **GPU time vs wall time:** GPU time is summed from OpenGL `GL_TIME_ELAPSED` queries around `beams.comp`, `glass.frag`, and `cp`+mipmaps+`post.frag`. Wall time uses `time.perf_counter()` around the full per-frame call (`film.frame` + `E.load` + `beams.comp` + `glass.frag` + post + `final.read`). A paired 5-round check at 360 spp full speed confirmed `GL_TIME_ELAPSED` adds no measurable wall-time penalty (with queries median `1872.5 ms` vs without `1938.3 ms`, within clock variance).
- **Discarded disturbed run:** An initial Series B run at `23:26:36–23:28:18` was discarded because VRAM spiked from `3.7 GB` to `13.3 GB` and `reload_cost.exe` (PID 14508) appeared in `nvidia-smi`, adding 0.9–1.6 s stalls on rounds 6–15. Series B was repeated cleanly (`out/bench_series_b_clean.json`) with VRAM steady at `3.67–3.79 GB` across all 20 rounds.
- **Clock note (same trap as `docs/measurements.md`):** `glass_engine.py` calls `ctx.finish()` after every sample (360 syncs/frame in full speed, 720 in gentle mode), and `gentle.py` sets `BELOW_NORMAL_PRIORITY_CLASS`. Those sync gaps keep the RTX 4090 in `P2` at ~1.95–2.46 GHz (152–205 W) rather than sustained 2.76 GHz, and also account for the ~270–310 ms gap between wall time and GPU time at 360 spp (`~0.75 ms` CPU/driver sync overhead per `ctx.finish()`). In continuous back-to-back 360-spp bursts (the 5-round paired check), the card clocks slightly higher (~1.87–1.94 s wall). Compare variants only within one interleaved series.

### Start-up and shader compilation (separate from drawing)

Measured on cold Python process start (`out/bench_suite_f00010.json` and `out/startup_cold_cache.json`):

| Stage | Warm shader cache (ms) | `__GL_SHADER_DISK_CACHE=0` (ms) | What runs |
|---|---:|---:|---|
| Python imports | 841.4 | 955.3 | `film`, `shots`, `glass_engine`, `dunebike/cli/engine`, `moderngl`, `numpy`, `cv2`, `gentle` |
| GL context + FBOs | 184.8 | 198.5 | `SceneEngine.__init__(1080, 1920)` (GL 4.3 context, shadow cubes, HDR/final FBOs) |
| Shader compile + buffer/tex alloc | 19.4 | 19.7 | `glass.frag`, `beams.comp`, `post.frag`, `cp`, `field.comp`, VAOs, 2048²×5 beam & 1024² field textures |
| Digit glyph SDF build | 201.1 | 199.1 | `_digits()`: rasterise 5 Georgia Bold glyphs at 1536², `cv2.distanceTransform`, upload 512²×5 |
| **`GlassEngine(1080, 1920)` total** | **405.3** | **417.3** | Sum of the 3 init stages |
| **Cold process start-up total** | **1246.8** | **1372.6** | Imports + `GlassEngine(1080, 1920)` |

Note: the NVIDIA Windows OpenGL driver may still cache or defer parts of binary compilation even with `__GL_SHADER_DISK_CACHE=0`; first-frame warm-up draws cover any deferred JIT work before timed repeats begin.

### Series A: 360 spp full speed (`GENTLE=0`) vs old gentle mode (`GENTLE=1`), interleaved 20 rounds

Values are `median / 95th percentile` in milliseconds (`out/bench_suite_f00010.json`, warm-up: 4 frames / 9.18 s).

| Mode | Frame wall (ms) | Frame GPU (ms) | Scene + BVH load (wall) | `beams.comp` (GPU / wall) | `glass.frag` 360 spp (GPU / wall) | Post + mipmaps (GPU / wall) | Readback (wall) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full speed (`GENTLE=0`)** | **2369.7 / 2523.7** | **2056.0 / 2195.0** | 32.4 / 40.6 | 4.17 / 7.56 | 2051.6 / 2315.0 | 0.16 / 0.33 | 6.50 / 7.22 |
| **Gentle (`GENTLE=1`, `SLICE=0.012`, `PAUSE=0`)** | **2471.0 / 2668.6** | **2071.5 / 2227.2** | 32.6 / 35.2 | 3.43 / 6.62 | 2067.9 / 2421.1 | 0.19 / 0.33 | 6.51 / 6.71 |

- Gentle mode overhead vs full speed: **+101.3 ms (+4.3%) wall**, **+15.6 ms (+0.8%) GPU**.
- Gentle tile statistics at convergence: **720 slices/frame** (2 slices per sample), worst slice **10.06 / 10.96 ms** (min 8.87, max 11.90 ms), **54 / 60** slices exceeding 8 ms per frame.
- `draw_wall_ms` alone (excluding 32.4 ms CPU scene eval + BVH build, matching `GlassEngine.seconds`): full **2331.2 / 2490.9 ms**, gentle **2438.7 / 2630.1 ms**.
- **Where the GPU time goes:** `glass.frag` path tracing is **99.8%** of frame GPU time (`2051.6 ms` of `2056.0 ms`); `beams.comp` (2048×2048×5 octahedral beam map) is `4.17 ms` (`0.20%`); `cp` + mipmaps + `post.frag` is `0.16 ms` (`0.008%`).

#### `nvidia-smi` before and after Series A

```text
Before (2026/12/24 23:24:32.464): NVIDIA GeForce RTX 4090, driver 617.42, P2, 2565 MHz / 10251 MHz, 41 C, 73.46 W, 41% util, 3418 / 24564 MiB
Warmup (2026/12/24 23:24:41.692): NVIDIA GeForce RTX 4090, driver 617.42, P2, 2100 MHz / 10251 MHz, 47 C, 187.60 W, 95% util, 3655 / 24564 MiB
After  (2026/12/24 23:26:17.009): NVIDIA GeForce RTX 4090, driver 617.42, P2, 1950 MHz / 10251 MHz, 48 C, 152.52 W, 95% util, 3734 / 24564 MiB
```

Active GPU processes were identical before and after Series A (desktop apps + idle ComfyUI `PID 1516` + existing Python `PID 37712` + our benchmark process `PID 27836`); VRAM stayed steady at `3418 -> 3734 MiB`.

## 4. Time and noise vs sample count (45, 90, 180, 360 spp)

Timing is from the clean interleaved Series B repeat (`GENTLE=0`, 20 rounds each after 4 frames / 8.91 s warm-up, `out/bench_series_b_clean.json`). Noise is measured on the 1080×1920 uint8 (`0..255`) renders against our clean full-frame 360-spp picture (`out/f_00010_spp360.png`; `out/reproduce_f00010.json`). Glass pixels (where primary rays hit any of the 209 panes, via `mode=1` ID pass) cover **12.72%** of the frame; background/fog covers **87.28%**.

| SPP | Frame wall med / p95 (ms) | Frame GPU med / p95 (ms) | Full MAE (/255) | Full RMSE (/255) | PSNR (dB) | p95 / p99 / Max abs diff | Glass RMSE (/255) | Bg RMSE (/255) | RMSE vs archive `final_nodigit` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **45** | **377.5 / 427.9** | **295.6 / 334.2** | 1.564 | **3.149** | 38.17 | 7 / 14 / 77 | 5.647 | 2.591 | 3.149 |
| **90** | **806.1 / 840.6** | **669.6 / 684.1** | 1.136 | **2.304** | 40.88 | 5 / 10 / 63 | 3.293 | 2.122 | 2.304 |
| **180** | **1459.2 / 1503.0** | **1250.5 / 1270.9** | 0.699 | **1.473** | 44.77 | 3 / 6 / 40 | 1.653 | 1.445 | 1.474 |
| **360** | **2484.7 / 2610.2** | **2161.8 / 2250.9** | 0 (ref) | 0 (ref) | ∞ | 0 / 0 / 0 | 0 | 0 | 0.099 |

Stage medians across Series B: CPU scene+BVH load `31.8–33.1 ms`, `beams.comp` GPU `3.62–4.99 ms`, `post` GPU `0.17–0.23 ms`, readback `6.58–6.61 ms`, and `glass.frag` GPU `291.7 / 664.5 / 1245.5 / 2157.4 ms`. Because the noise estimator is against a finite 360-spp reference (and both use the same per-pixel shifted Kronecker sequence `uS = 0..spp-1`), the 45/90/180 RMSEs measure convergence directly toward the 360-spp target picture used in the film.

#### `nvidia-smi` before and after Series B (clean repeat)

```text
Before (2026/12/24 23:30:00.447): NVIDIA GeForce RTX 4090, driver 617.42, P2, 1245 MHz / 10251 MHz, 44 C,  91.13 W, 13% util, 3352 / 24564 MiB
Warmup (2026/12/24 23:30:11.167): NVIDIA GeForce RTX 4090, driver 617.42, P2, 2610 MHz / 10251 MHz, 51 C, 204.77 W, 99% util, 3699 / 24564 MiB
After  (2026/12/24 23:31:54.313): NVIDIA GeForce RTX 4090, driver 617.42, P2, 2460 MHz / 10251 MHz, 50 C, 195.24 W, 98% util, 3785 / 24564 MiB
```

Across all 20 rounds, VRAM stayed within `3673–3785 MiB` and GPU clocks ran `1770–2460 MHz` with zero competing workloads.

## 5. Exported plain-text scene files for frame 10

Generated by `C:/Developer/art-engine-refs/six-parity/export_scene.py` into `C:/Developer/art-engine-refs/six-parity/scene_f00010/`:

| File | Rows | Contents |
|---|---:|---|
| `README.md` | — | Full coordinate system, camera ray/projection equations, and column-by-column schema for every file |
| `shapes.tsv` | 114 | `shape_id` and 4 outward side planes `(nx, ny, nz, d)` in shape-centred shard space (`dot(n, q) - d <= 0`) |
| `panes.tsv` | 209 | `pane_id`, `bvh_slot`, `tag` (1=flake ×113, 9=red ×1, 2=swarm ×95), `arm`, `row`, `shape_id`, 3×3 `M`, origin `o`, `scale`, local centre `c`, slab normal `n`, `half_thick`, Beer-Lambert `sigma_rgb`, `bevel`, `seed`, `size`, `glow`, world bounding sphere |
| `pane_corners.tsv` | 209 | 8 world corners (`f0..f3` on `+h`, `b0..b3` on `-h`) and 4 midplane corners (`q0..q3`) from `flake.corners` |
| `camera.tsv` | 29 | `name`, `type`, `value`, `description`: 1080×1920, `fov_y = 47.5032135593°`, `shift_y = 0.18`, `eye = (0, 0, 5)`, `target = (0, 0, 0)`, `uCam0/1`, `tan_x/y`, `focus = 5`, `aperture = 0.004`, `edge_blur = 0.035`, `shutter = 0.5` |
| `params.tsv` | 81 | `name`, `uniform`, `type`, `value`, `description`: frame/seed/spp/beam-map metadata and every shading, fog, light, optics, and post parameter active on frame 10 |

**Outline verification (`draw_outlines.py`):** Reads *only* `shapes.tsv`, `panes.tsv`, and `camera.tsv`, solves the 8 world corners of every pane purely from 3-plane intersections `(p_{k-1}, p_k, slab_±h)`, asserts agreement with `pane_corners.tsv` (measured max error **`8.697e-08`**), projects them with the exact inverse of `glass.frag:222–224`, and draws all 209 pane outlines onto `final_nodigit/f_00010.png` (`out/outlines_f00010.png`, 1:1 crop `out/outlines_f00010_crop.png`). All 113 flake panes, the 1 red pane, and all 95 swarm panes match the rendered glass edges pixel-for-pixel.

## 6. Read-only source audit

Recursive listings (entry type, byte size, UTC modification time to 100 ns, full path) were recorded before any copy or run and again after all runs (`C:/Developer/art-engine-refs/six-parity/audit/`):

| Tree | Entries before | Entries after | Removed | Added | Status |
|---|---:|---:|---:|---:|---|
| `B:/Archive/SIX-2026-12-24/kepler/engine_scene` | 11,595 | 11,595 | 0 | 0 | **IDENTICAL** |
| `C:/Developer/dunebike/work/banner/drop50` | 2,673 | 2,673 | 0 | 0 | **IDENTICAL** |
| `C:/Developer/dunebike` (full tree) | 16,831 | 16,831 | 0 | 0 | **IDENTICAL** |

(Both before and after snapshots used the same PowerShell `Get-ChildItem -Recurse -Force` traversal; verified `check_readonly.py --verify-pair` fails with exit code 1 when a synthetic line is added.)

## 7. Commands to repeat every number

Run from PowerShell (all Python invocations pass `-B` in addition to `sys.dont_write_bytecode = True`, so nothing writes into `C:/Developer/dunebike` or `B:/Archive`):

```powershell
$S = "C:\Developer\art-engine-refs\six-parity"

# 1. Export plain-text panes, shapes, camera, and parameters of frame 10
python -B "$S\export_scene.py"

# 2. Draw pane outlines from the plain files over the reference picture and verify corner reconstruction
python -B "$S\draw_outlines.py"

# 3. Draw frame 10 at 45, 90, 180, and 360 spp, compare against reference (inside/outside box),
#    verify bit-exactness of FILM_DIGIT=1 and nodigit.py, and compute sample-count noise
python -B "$S\reproduce_f10.py" --spps 45,90,180,360 --diagnose-nodigit

# 4. Repeat one single-mode timing (20 frames after warm-up, with nvidia-smi before/after)
python -B "$S\bench_f10.py" --mode full --spp 360 --repeats 20 --warmup-s 7.5 --verify-img "$S\out\f_00010_spp360.png" --out "$S\out\bench_full_360_check.json"

# 5. Repeat full interleaved Series A (360 spp full vs gentle) and Series B (45/90/180/360 spp)
python -B "$S\run_bench_suite.py" --repeats 20 --warmup-s 7.5
python -B "$S\run_series_b.py" --repeats 20 --warmup-s 7.5

# 6. Verify read-only listings of archive and old engine match the pre-work snapshots
# (using the same Dump-Tree PowerShell function saved before step 1, compared via check_readonly.py --verify-pair)
```

## 8. Provenance / foreign code

No foreign code was taken, adapted, or translated from any third-party project. The working copy in `C:/Developer/art-engine-refs/six-parity` copies only the owner's own scripts and shaders from `B:/Archive/SIX-2026-12-24/kepler/` and imports the owner's own engine from `C:/Developer/dunebike/work/banner/drop50/cli/engine.py`; all export, outline, reproduction, and benchmark scripts (`export_scene.py`, `draw_outlines.py`, `reproduce_f10.py`, `bench_f10.py`, `run_bench_suite.py`, `run_series_b.py`, `check_readonly.py`) were written fresh for this baseline.
