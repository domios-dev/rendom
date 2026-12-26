# GPU measurements

RTX 4090 (24,564 MiB), Windows 11, driver 617.42, Vulkan 1.4.351. Throwaway probes: `probes/` (never imported by the engine); raw JSON: `probes/results/*.json`.

## Decisions

| # | Question | Decision | Evidence |
|---|---|---|---|
| 1 | wgpu or raw Vulkan | **raw Vulkan (`ash`)** | Equal GPU speed; wgpu only takes TLAS instances from CPU (100k boxes × 8s = 136 ms wall vs 14 ms) |
| 2 | Pieces in accel | **unit-box instances, TLAS rebuilt with `PREFER_FAST_BUILD` per sample** | 0.27 ms/build at 100k; single mesh costs 1.14 ms and 3× memory |
| 3 | Ray query or RT pipeline | **ray query in compute** | Within 0–7 % (under noise); no SBT, free slicing; SER was 6–49 % slower |
| 4 | Distance field | **marched in shader, clipped by box hit** | Equal at 3k; procedural AABB in TLAS traces 12–15 % slower at 100k |
| 5 | Slang or GLSL | **Slang** | Bit-identical pixels, richer file:line:col errors; 1-line edit→pipeline = 2.0 s (GLSL 2.2 s), >95 % in driver |
| 6 | Timestamps | **one per pass, always on** | Pass sums match whole-frame within 1 %, no measurable wall cost |
| 7 | Gentle mode | **~16 ms submissions, low priority (graphics queue), no pauses** | Free; driver already preempts compute (2nd process wait ≤8 ms even beside 150 ms uncut) |
| 8 | Determinism | **bit-identical frames for one SPIR-V, driver, and card** | All 5 cases identical at 3k and 100k boxes |
| 9a | Up to 1M pieces | **allowed; landed pieces in a second TLAS** | 1M rebuilt = 1.75 ms/s; 90 % landed = 0.27 ms/s |
| 9b,c | Dust (2M points) | **integer-summed splats against per-sample depth** | 1.2 ms at 8s vs 31 ms and 2× noise in accel; absent in reflections |

## How it was measured

**Probe scene (sections 1–9):** 1080×1920, 3,000 boxes (S, 1 tower) or 100,000 boxes (L, 34 towers) moved on GPU as `f(film_time)` per time sample, plus a 5-octave raymarched rock (≤160 steps) and water plane; 1 shadow ray per hit, 1 reflection ray per water hit. Format `med/p95` (60 repeats after warm-up; 20 for sections 5 and 7), variants interleaved frame by frame.

**Conditions & traps:**
- **Clock warm-up trap:** RTX 4090 needs ~6 s of steady load to climb from 1.3 to 2.7 GHz and drops back on gaps (same variant read 8.3 vs 15.1 ms across CPU gaps). Probes warm up 7 s; compare only within one table and sample count; keep the card fed.
- **Card load:** Sections 1–9 ran with normal desktop load (~30–45 % at 345 MHz idle / ~10 % at full clock, causing ≤5 ms p95 spikes; runs touched by concurrent renders were discarded, `probes/results/log.txt`). Sections 10, 12, 13, and the speed race ran **alone on the card** (`card.py alone`).
- **Validation:** All Vulkan probes passed Khronos validation 1.4.370 with sync checks (`--validate`, verified via `probes fault`); timings ran without validation. Tools (Slang 2026.24.2, Vulkan SDK 1.4.370.0) live in `../art-engine-refs/tools` (`ART_TOOLS`).
- **Commands** (`P = cargo run --release --manifest-path probes/Cargo.toml --`): `api`, `accel`, `pipeline`, `field`, `compile`, `timing`, `gentle`, `same`, `pieces`, `dust`, `still` (all: `python probes/run_all.py`; `python probes/tables.py [name]` prints the full tables).

## 1. wgpu or raw Vulkan

Missing in wgpu 31.0.1 vs `ash 0.38`: **no GPU-written TLAS instances** (`Tlas` takes a CPU list), **no refit**, **no public queue priority or second queue**, and **no Slang→WGSL ray queries** (Slang E36107, leaving unchecked `PASSTHROUGH_SHADERS`).

| Boxes | Samples | Variant | Build, ms/s | Trace, ms/s | GPU, ms | Wall, ms | CPU rec, ms |
|---|---:|---|---:|---:|---:|---:|---:|
| 3,000 | 8 | ash inst (GPU) | 0.210/0.253 | 1.673/2.244 | 15.13/19.75 | 15.72/20.12 | 0.10/0.20 |
| 3,000 | 8 | wgpu inst (CPU) spirv | 0.226/0.270 | 1.652/2.286 | 15.19/20.32 | 19.02/23.98 | 3.21/3.95 |
| 100,000 | 8 | ash inst (GPU) | 0.409/0.964 | 1.106/2.067 | 13.30/20.64 | 14.04/21.00 | 0.12/0.25 |
| 100,000 | 8 | ash mesh | 2.070/2.768 | 1.132/1.752 | 27.50/33.74 | 28.01/34.15 | 0.16/0.28 |
| 100,000 | 8 | wgpu inst (CPU) spirv | 0.422/1.019 | 1.117/1.705 | 13.45/19.94 | **136.25**/148.28 | 120.59/133.23 |
| 100,000 | 8 | wgpu mesh spirv / wgsl-chk | 1.902 / 2.051 | 1.175 / 1.299 | 27.24 / 27.97 | 31.26 / 31.63 | 0.80 / 0.78 |
| 100,000 | 16 | ash inst (GPU) | 0.404/0.692 | 1.266/1.604 | 28.05/33.40 | 29.38/34.87 | 0.16/0.22 |
| 100,000 | 16 | wgpu inst (CPU) spirv | 0.444/0.746 | 1.304/1.602 | 30.48/35.18 | **295.16**/312.41 | 250.41/263.07 |

**Pixels vs ash:** `wgpu mesh spirv` = 0 differing pixels; `wgpu inst (CPU)` differs on 130 (3k) / 3,088 (100k) pixels >1/255; checked WGSL adds 3–14 % trace cost and 21–65 pixels >1/255.
**Decision: raw Vulkan (`ash`).** CPU instance upload costs ~16 ms/sample at 100k boxes (1 thread); a merged mesh costs 4–5× the build. **Revisit if:** wgpu adds GPU-buffer TLAS instances + refit, or non-Windows/non-NVIDIA targets are required.

## 2. How pieces enter the acceleration structure

`inst`: instances of 1 unit box. `mesh`: 1 merged triangle mesh. `aabb`: procedural boxes in shader. `refit`: built on sample 0, refit after. Moving boxes costs <0.01 ms (3k) / ~0.05 ms (100k) per sample.

| Boxes | Samples | Variant | Build, ms/s | Trace, ms/s | GPU, ms | Wall, ms | Struct/Scratch/In, MB |
|---|---:|---|---:|---:|---:|---:|---|
| 3,000 | 8 | inst/fastbuild | 0.133/0.138 | 0.899/1.284 | 8.31/11.39 | 8.68/11.91 | 0.53/0.25/0.19 |
| 3,000 | 8 | inst/fasttrace | 0.133/0.157 | 0.887/1.308 | 8.23/11.66 | 8.49/11.96 | 0.91/0.33/0.19 |
| 3,000 | 8 | inst/refit | 0.030/0.031 | 0.896/1.330 | 7.47/10.94 | 7.77/11.44 | 1.05/0.24/0.19 |
| 3,000 | 8 | mesh/fastbuild | 0.253/0.624 | 0.899/1.287 | 9.26/12.97 | 9.61/13.25 | 1.96/0.30/0.72 |
| 3,000 | 8 | aabb/fastbuild | 0.165/0.228 | 0.898/1.316 | 8.55/11.97 | 9.04/12.28 | 0.08/0.23/0.07 |
| 3,000 | 16 | inst/fastbuild | 0.133/0.145 | 0.901/1.127 | 16.62/20.25 | 16.98/20.56 | 0.53/0.25/0.19 |
| 3,000 | 16 | inst/refit | 0.023/0.023 | 1.035/1.083 | 17.01/17.78 | 17.33/18.06 | 1.05/0.24/0.19 |
| 100,000 | 8 | inst/fastbuild | 0.272/0.305 | 0.607/1.014 | 7.38/10.87 | 7.67/11.20 | 17.35/8.24/6.40 |
| 100,000 | 8 | inst/fasttrace | 0.276/0.304 | 0.625/1.021 | 7.54/10.94 | 7.83/11.24 | 30.15/10.95/6.40 |
| 100,000 | 8 | inst/refit | 0.086/0.088 | 0.627/1.000 | 6.05/9.19 | 6.31/9.65 | 34.69/7.85/6.40 |
| 100,000 | 8 | mesh/fastbuild | 1.139/1.548 | 0.661/1.031 | 14.96/18.26 | 15.31/18.57 | 65.13/9.75/24.00 |
| 100,000 | 8 | aabb/fastbuild | 0.287/0.306 | 0.726/1.135 | 8.22/11.57 | 8.57/11.92 | 2.51/7.62/2.40 |
| 100,000 | 16 | inst/fastbuild | 0.272/0.449 | 0.610/0.815 | 14.80/18.41 | 15.24/18.73 | 17.35/8.24/6.40 |
| 100,000 | 16 | inst/refit | 0.072/0.085 | 0.630/0.845 | 11.93/15.48 | 12.24/15.78 | 34.69/7.85/6.40 |
| 100,000 | 16 | mesh/fastbuild | 1.173/1.354 | 0.685/0.879 | 33.01/33.87 | 33.42/34.26 | 65.13/9.75/24.00 |

**Decision: unit-box instances, TLAS rebuilt with `PREFER_FAST_BUILD` per sample.** `PREFER_FAST_TRACE` gained nothing; procedural AABBs traced 16–23 % slower at 100k (fallback if memory binds: 13 vs 32 MB total). Refit saves 0.2 ms/sample at 100k (optional flag, not default: differs on 3 pixels at 100k and degrades on fast motion). **Revisit if:** hundreds of time samples per frame.

## 3. Ray query or ray tracing pipeline

`reorder` = `VK_EXT_ray_tracing_invocation_reorder` on camera and reflection rays.

| Boxes | Samples | Variant | Build, ms/s | Trace, ms/s | GPU frame, ms |
|---|---:|---|---:|---:|---:|
| 3,000 | 8 | inst query/pipe/reorder | 0.136/0.135/0.135 | 0.908/0.923/1.043 | 8.42/8.52/9.53 |
| 3,000 | 16 | inst query/pipe/reorder | 0.133/0.133/0.133 | 0.914/0.957/1.027 | 16.83/17.74/18.72 |
| 100,000 | 8 | inst query/pipe/reorder | 0.272/0.273/0.273 | 0.625/0.633/0.903 | 7.53/7.59/9.77 |
| 100,000 | 16 | inst query/pipe/reorder | 0.272/0.273/0.273 | 0.620/0.653/0.925 | 14.93/15.55/20.50 |
| 100,000 | 16 | mesh query/pipe/reorder | 1.219/1.190/1.180 | 0.644/0.679/0.762 | 32.63/33.14/34.45 |

**Decision: ray query in compute.** Within 0–7 % (under noise), no SBT/payloads, free tile slicing, compute-queue compatible. SER lost 6–49 % because all hits shared one short shader. **Not measured / revisit if:** many long divergent material shaders.

## 4. How the distance field joins

"Shader": trace boxes, then march rock up to box hit. "Accel": rock as procedural AABB in TLAS.

| Boxes | Samples | Variant (shader / accel) | Trace, ms/s | GPU frame, ms |
|---|---:|---|---:|---:|
| 3,000 | 8 / 16 | inst | 0.893/0.922 · 0.898/0.904 | 8.26/8.52 · 16.60/16.72 |
| 100,000 | 8 / 16 | inst | 0.606/0.696 · 0.611/0.689 | 7.36/8.08 · 14.80/16.06 |
| 100,000 | 16 | mesh | 0.644/0.705 | 32.66/33.68 |
| 100,000 | 16 | aabb | 0.760/1.093 | 17.12/24.04 |

**Decision: march in shader and compare by distance.** Putting the field in TLAS slowed 100k tracing by 12–15 % (instances), 6–12 % (mesh), and 42–46 % (AABBs). Edge pixels differ where marches stop differently. **Revisit if:** many separate fields far apart (see "Shapes by name" below).

## 5. Slang or GLSL

934 shader lines (616 in film include). Library init once/process: Slang 81 ms, shaderc 1 ms.

| Lang | Opt | Source→SPIR-V, ms | Driver cold, ms | Driver opt off, ms | 1-line edit→ready, ms | Driver cache, ms | Our `.pipe` cache, ms | SPIR-V, KB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| slang | on | 86.9/91.6 | 1918/2004 | 1902/2084 | 2003/2108 | 1.0/1.1 | 1.2/1.7 | 84 |
| glsl | off | 11.5/13.2 | 2149/2229 | 2113/2210 | 2160/2241 | 1.0/1.1 | 1.2/1.4 | 118 |
| glsl | on | 1950.9/2112.8 | 1616/1806 | 1634/1738 | 3589/3919 | 1.5/1.9 | 2.0/2.2 | 1328 |

**Decision: Slang.** Bit-identical pixels to GLSL (section 8); both report the right file and line in includes (missing `;` points to next line), while Slang adds column, source snippet, and expected token/type. Over 95 % of the 2.0 s reload is driver compile time.
**Traps & contracts:** compile reloads on a background thread while keeping the old pipeline live; persist `VkPipelineCache` (**1.2 ms** restore); driver opt-off saves nothing; never enable shaderc's optimizer (+2 s, 1.3 MB SPIR-V); use `typealias`, never `#define` for type aliases (breaks file:line attribution); suppress Slang warning `E41012`.

## 6. Do the passes add up

| Boxes | Samples | clear/move/build/trace, ms | Pass sum, ms | Whole (2 ts), ms | Wall (all/none), ms |
|---|---:|---|---:|---:|---:|
| 3,000 | 8 | 0.017/0.034/1.210/8.413 | 9.69/13.45 | 9.66/13.53 | 9.87/9.82 |
| 3,000 | 16 | 0.017/0.067/2.135/14.127 | 16.57/20.09 | 16.56/20.31 | 17.85/17.13 |
| 100,000 | 8 | 0.017/0.162/2.252/5.431 | 7.96/10.86 | 7.94/11.43 | 8.21/8.16 |
| 100,000 | 16 | 0.017/0.325/4.485/10.504 | 15.44/18.88 | 15.31/19.11 | 15.67/15.77 |

**Decision: per-pass timestamps always on.** Pass sums agree with whole-frame timestamps within 1 % with no measurable wall overhead (valid only across barrier-separated passes, not overlapping dual-queue passes). Wall exceeds GPU by 0.1–1.3 ms/submission.

## 7. Gentle mode

100,000 boxes × 100 samples (~104–148 ms), 5 rounds × 4 frames interleaved; 60 Hz second process submits tiny GPU work (alone: 0.20/4.21 ms, worst 7.08–7.54 ms). Numbers shown as `1-in-flight / 2-in-flight`:

| Queue / Priority | Target, ms | Subs | Longest sub, ms | Frame wall, ms | 2nd process wait, ms (worst) |
|---|---|---:|---|---|---|
| Graphics / Default | whole / 16 | 1 / 8 | 147.3/140.9 · 19.0/19.5 | 148.1/141.6 · 132.8/140.5 | 0.57/0.58 (4.73) · 0.52/0.53 (4.46) |
| Graphics / Low | whole / 16 | 1 / 7–8 | 138.5/144.9 · 18.7/19.3 | 140.0/145.6 · 127.5/106.4 | 0.38/0.36 (3.58) · 0.33/0.36 (7.69) |
| Graphics / Low | 8 / 4 (2 in-fl) | 14 / 29 | 11.5 / 7.4 | 105.9 / 108.2 | 0.34 (0.55) / 0.33 (0.51) |
| Compute / Low | whole / 16 (2 in-fl) | 1 / 7 | 104.1 / 19.1 | 104.8 / 103.4 | 0.54 (3.31) / 0.55 (2.91) |

**Decision: ~16 ms submissions, low global priority on graphics queue in gentle mode, no pauses.**
- Cutting cost nothing measurable (-27 % to +3 %, desktop noise), **only when splitting across whole samples first**: fixed 32-row bands made frames **5× slower**.
- Cutting did not lower the 2nd process's wait (0.3–0.6 ms median, ≤7.7 ms worst everywhere — driver preempts compute); low priority on graphics queue cut median wait ~0.5→0.35 ms (no effect on compute queue). Small targets overshoot (16→19, 8→11.5, 4→7.5 ms). Short submissions avoid WDDM's ~2 s TDR, allow fast cancel, and report progress.
- **Not measured:** heavy concurrent GPU apps, video playback frame drops, or OpenGL full-screen draws.

## 8. Is the picture the same

SHA-256 over raw 32-bit float pixels (8 samples, film time 2.0):

| Case | 3,000 boxes | 100,000 boxes |
|---|---|---|
| Repeat (same proc, 2nd proc, frame order `3,1,2`, bottom-up bands, 50×64-row subs, 2-in-flight time cuts, new device/accel) | **bit-identical** | **bit-identical** |
| Fast-trace build, GLSL vs Slang, compute queue, refit vs refit (new device/order) | **bit-identical** | **bit-identical** |
| Time samples summed in reverse | differs: 1.79M px (0 >1/255, max 2.38e-7) | differs: 1.79M px (0 >1/255, max 2.38e-7) |
| Refit vs rebuild | **bit-identical** | differs: 3 px (1 >1/255, max 0.0191) |
| Mesh vs instances | differs: 183k px (89 >1/255, max 0.137) | differs: 460k px (186 >1/255, max 0.146) |
| RT pipeline vs ray query | differs: 1.57M px (91 >1/255, max 0.137) | differs: 1.33M px (160 >1/255, max 0.144) |

**Contract:** bit-identical frames for one SPIR-V, driver, and card require: (1) fixed sample-sum order (`0, 1, 2, …`), never split across processes without fixed-order summation; (2) integer accumulation for multi-thread splats (section 9); (3) build/trace mode (`instances`/`mesh`, `rebuild`/`refit`, `query`/`pipeline`) inside frame identity (`rendom-render/src/identity.rs`). Driver updates (not measured) need a small regression tolerance.

## 9. Very many pieces and dust

### a. Pieces

90 % landed pieces either rebuilt every sample, placed in a second TLAS (rebuilt only when pieces land), or merged into one triangle mesh:

| Boxes | 90 % landed | Move/Build/Trace, ms/s | Frame (8s), GPU ms | Built once, ms | Struct/Scratch, MB |
|---|---|---|---:|---:|---|
| 100,000 | rebuilt / 2nd TLAS / 1 mesh | 0.040/0.272/0.625 · 0.006/0.149/0.636 · 0.007/0.151/0.632 | 7.52 / 6.36 / 6.33 | — / 0.3 / 5.1 | 17/8 · 29/1 · 77/1 |
| 300,000 | rebuilt / 2nd TLAS / 1 mesh | 0.054/0.631/0.585 · 0.017/0.230/0.622 · 0.017/0.231/0.629 | 10.31 / 7.02 / 7.05 | — / 0.9 / 33.6 | 52/24 · 84/2 · 232/2 |
| 1,000,000 | rebuilt / 2nd TLAS / 1 mesh | 0.150/1.746/0.288 · 0.040/0.273/0.358 · 0.040/0.273/0.350 | 17.74 / 5.42 / 5.33 | — / 2.3 / 121.1 | 173/79 · 205/8 · 773/8 |

**Decision: allow up to 1M scripted pieces; landed pieces go in a second TLAS rebuilt only when pieces join it.** One mesh traces no faster and costs 773 MB / 121 ms vs 205 MB / 2.3 ms. Landed membership must derive solely from film time (sort by arrival). When all have landed, methods differ by ≤53 px >1/255 (part of frame identity). Trace drops at 1M only because near stones occlude the view.

### b and c. Dust: 100,000 flying stones and 2,000,000 lit points

Points (0.4–1.1 px across) moved as `f(t)` per sample, lit once/frame (1 shadow ray). `splat`: 2×2 integer-summed compute splat against per-sample depth. `accel`: 2M procedural spheres rebuilt per sample.

| Samples | Dust | Trace, ms | Dust passes, ms | Frame GPU, ms | Dust mem, MB | Mean | Noise (2-seed RMS) | Error vs 128s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | none | 4.98 | 0 | 7.49/10.99 | 0 | 0.1337 | 0.0263 | 0.0210 |
| 8 | splat | 5.04 | 1.13 (0.33 light + 0.76 splat + 0.04 add) | **8.71**/12.21 | **41** | 0.1560 | **0.0263** | **0.0220** |
| 8 | accel | 11.88 | 23.16 (0.37 light + 0.44 move + 22.35 build) | 38.14/38.67 | 292 | 0.1545 | 0.0563 | 0.0423 |
| 16 | none | 9.73 | 0 | 14.98/18.50 | 0 | 0.1337 | 0.0186 | 0.0145 |
| 16 | splat | 10.02 | 1.90 (0.33 light + 1.53 splat + 0.04 add) | **17.78**/23.37 | **41** | 0.1560 | **0.0186** | **0.0148** |
| 16 | accel | 28.39 | 43.85 (0.37 light + 0.88 move + 42.60 build) | 77.35/97.30 | 292 | 0.1545 | 0.0399 | 0.0303 |

**Decision: integer-summed splats.** Adds 1.2 ms (8s) / 2.8 ms (16s), 41 MB, bit-identical, zero added noise (`accel` adds 31–62 ms, 292 MB, and **2× noise** from sub-pixel hit luck). Mean brightness agrees within 1 % (+7 % on dust share because additive splats never self-occlude).
**Limits of splats:** absent in reflections and behind refraction (water needs a mirrored splat pass; glass/curved mirrors need a few 10k larger points in accel), additive only, 4-pixel footprint too small for huge near points, uneven fog needs a march lookup, fast sparks need streaks.

## 10. Pieces that are no boxes

Measured 25 December 2026 alone on the card (`card.py alone`, `rendom-geometry --example shapes -- cost` / `-- mason`), 1080×1920, 1 camera + 1 shadow ray, all pieces moving, 2–3 rounds × 30 repeats after 6 s warm-up. Broken blocks have 8–13 faces; camera is farther at 100k than 3k (compare within one count). `plain` = sharp, `edges` = real bevel planes, `slate` = relief + bevels + chips.

| Pieces | What | Place/Build, ms | Trace (plain / edges / slate), ms | Shadow (plain / edges / slate), ms | Struct/Shapes, MB |
|---|---|---:|---|---|---|
| 3,000 | boxes | 0.004/0.120 | 0.58 / — / 6.76 (5.22–6.81) | 0.10 / — / 2.21 | 1.54/0.00 |
| 3,000 | 1 / 100 / 3,000 shapes | 0.004/0.119 | 0.54–0.58 / 1.20–1.37 / 8.90–9.09 | 0.21–0.22 / 0.44–0.49 / 4.28–4.53 | 1.54 / 0.01–4.07 |
| 100,000 | boxes | 0.022/0.252 | 0.54 / — / 1.64 (1.25–2.08) | 0.10 / — / 0.97 | 51.16/0.00 |
| 100,000 | 1 / 100 / 3,000 shapes | 0.022/0.254 | 0.66–0.70 / 1.13–1.30 / 2.97–3.45 | 0.24–0.26 / 0.40–0.49 / 1.11–1.29 | 51.16 / 0.40–4.46 |
| 30,000 | boxes | 0.008/0.165 | 0.57 / — / 4.97 (4.92–8.36) | 0.10 / — / 1.89 | 15.35/0.00 |
| 30,000 | mason's stones | 0.008/0.165 | 0.63 / 1.22 / 3.80 | 0.20 / 0.46 / 1.31 | 15.35/0.13 |

- **Shape count barely matters:** 1 → 3,000 shapes adds ≤1/6 trace time, ~1.3 kB/shape + 4 B/piece, zero build/structure change. Films may use up to thousands of distinct shapes (3,000 = 4 MB).
- **Surface dominates:** real bevels ~2× sharp trace (~0.6 → 1.3 ms); relief dominates both boxes and shapes. Pixel-size LOD (`docs/ARCHITECTURE.md` section 8) cut 30k rough mason stones from 8.5/4.6 ms to 3.80/1.31 ms (100k rough shapes: 5.0/3.1 → 3.45/1.29 ms).
- **Uncertainty trap:** Unbracketed rows agreed within 3 %, but relief boxes varied up to 1.7× and one 100-shape run dropped to half memory clock (5× slower); treat shape-vs-box ratios below 1.5× as rough.

## 11. The start of a film

`Renderer::new` (49 engine passes; 50 with 3 film shaders) + one 36×64 frame (`rendom-render/tests/start.rs`, shared machine, seconds):

| Case | Before (total: Slang / pipe) | Now (total: Slang / pipe) |
|---|---|---|
| Cold (empty caches) | 6.8 (5.5 / 1.2) | 9.8 (5.3 / 4.4) |
| Same film in a **new folder** | 5.7–8.5 (5.6–8.2 / 0.03–0.22) | **0.11–0.24** (0.06–0.09 / 0.02–0.13) |
| With film shaders, new folder | 5.9–7.8 (5.7–7.7 / 0.03–0.13) | 0.7–2.0 (0.6–1.9 / 0.03–0.13) |

Shader cache keys index search folders by list position instead of absolute path, so engine passes compile once across folders and temp tests; film shaders still compile per folder for full-path errors. Pipeline cache files carry a leading digest (corrupt files rebuild safely); an in-memory pipeline store would save ≤0.13 s so none was added.

## 12. Copies of a model

Measured 25–26 December 2026 alone on the card (`card.py alone`, `final` 1080×1920, 32 samples, `rendom-render --example pass_cost`). "Room" = VRAM above idle (~519 MB baseline/film).

| Scene | Tables | Read/Setup, s | Room (film/+frames), MB | Trace/Shadow/Frame, ms |
|---|---:|---:|---|---|
| beat04, 91,303 blades as pieces (before / after copies) | 22 MB | 0.08/0.32 | 681 / 1,795 | 416/398/1,155 · 412/396/1,149 |
| beat04 as 3,043 tufts (3 models × 30) | 0.4 MB | 0.04/0.19 | 671 / 1,755 | 418 / 400 / 1,159 |
| beat04, 1 model per object (1 copy each) | 12 MB | 0.19/0.31 | **803** / 1,883 | 419 / 405 / 1,166 |
| meadow, 1,023,318 boxes as pieces | 250 MB | 2.18/1.58 | 631 / 1,905 | 59.9 / 15.3 / 192 |
| meadow as 10,100 upright / leaning copies | 1.0–1.2 MB | 0.02/0.05 | 519 / 1,425 | 70.6 / 14.2 / 196 |
| 1M blades (3 boxes each), 30,600 full tufts | 3.6 MB | 0.06/0.08 | 522 / 1,436 | 90.6 / 18.4 / 220 |
| same, every tuft at 1/4 or 1/8 bodies (near too) | — | — | — | 70.8/14.8/196 · 63.2/13.2/187 |
| meadow, 5,000 copies, calm / in wind | — | — | — | 61.8/13.2/185 · 62.2/13.4/190 |

- **Copies save memory and load time, not trace speed:** 1M boxes take 480 MB less and load 100× faster at +18 % trace (+2 % frame). A 1-copy model costs ~1.3 kB/body vs 0.1 kB/piece (0.5 kB with frame buffers); models pay off from **≥3 copies**.
- **No far-LOD tufts:** simplifying *every* tuft (near included) saves ≤15 % and risks popping.
- **Wind costs 5 ms/frame** (3 %) for 5,000 copies (4.2 ms rebuilding the copy TLAS across 32 samples). Films without copies stay bit-identical and within 1.2 %. Not measured: all-moving copies, >31,000 bodies/model, compacted model BLASes.

## 13. Meshes of triangles

Measured 26 December 2026 (`a995d2b`), alone on the card, `final` (1080×1920, 32 samples), median of 3 frames after 2 warm-ups, twice in reversed order (~517 MB baseline film VRAM).

| Scene | Read+setup, s | Room, MB | Trace/Shadow/Frame, ms |
|---|---:|---:|---|
| 1 urn, 1,000,000 tris (compacted / uncompacted) | 0.21 / 0.23 | 562 / 646 | 46.3/13.1/191 · 45.9/12.8/189 |
| 1,003,302 small boxes on same skin | 2.80 | 629 | 68.2 / 13.1 / 217 |
| 1,000 copies of urn: 172,800 / 10,800 / 720 tris | 0.09 / 0.04 / 0.05 | 526 / 518 / 517 | 55.3/12.6/186 · 52.8/10.7/183 · 50.9/10.1/178 |
| 1,000 boxes | 0.03 | 517 | 51.9 / 9.4 / 175 |

- **1M triangles beat 1M boxes:** 45 vs 112 MB above baseline, 2/3 the trace time (3.6 vs 2.6 G-rays/s across 213M rays/frame).
- **Copies share mesh memory:** 1,000 urns of 172,800 tris cost 9 MB above 1,000 boxes. **No mesh LODs:** dropping every urn (near too) to 720 tris saves only 4 % of a frame.
- **Optimisations:** BLAS compaction saves 84 of 129 MB/M-tris (0 ms trace change); packed normals (4 B vs 12 B) and colours (4 B vs 16 B); alpha-cutout triangle sorting saves 3 % on opaque models marked cutout (67.6 vs 74.0 ms trace+shadow), 0 % on all-cutout leaf cards.
- **Films without meshes:** bit-identical; tower frame 96 was 810 ms before (`bb718a9`) and 808 ms after (`eb2f8a7`).

**Distance function vs baked triangles** (2 m rock via `rendom bake form`, 2 cm cells: 31,932 tris in 2.6 s; mean error 0.05 mm, max 3.4 mm; shared file):

| Rocks | Function (trace/shadow/frame, ms) | Baked triangles (trace/shadow/frame, ms) |
|---:|---|---|
| 1 | 119.5 / 42.0 / 268.5 | **53.5 / 9.6 / 169.5** |
| 60 | 330.0 / 94.0 / 537.5 | **50.0 / 10.7 / 174.0** |
| 300 | 596.5 / 142.0 / 866.5 | **49.5 / 11.7 / 189.5** |

**Default: bake from the first shape on** for anything that keeps its form (moved or copied included). Keep a function only for per-frame deforming forms or interactive parameter tuning.

## The race for speed

Frozen test film (`../art-engine-refs/bench/film`, `tools/bench/bench.py`, `../art-engine-refs/bench/RULES.md`): `final` (1080×1920, 32 samples), warm `gpu_ms` median of 5 alone on the card vs 1,024-sample `exact` references. All passed rounds stayed bit-identical across alone/row/order/resume checks.

| Round | Commit | Summary | 4-frame sum, ms | Worst RMS sRGB/lin | Verdict |
|---|---|---|---:|---:|---|
| 0 | `3051586` | Baseline (32s; top passes trace/air/shadow/ask; repeatability 0.11 %) | 6,142.6 | 0.01818/0.01319 | baseline |
| 1–3+fog | `0cf81ab` (`focus=0`) | Ray/cluster/fog speedups + precise math (fog-step bias ~0.05/255) | 3,234.4 (-47.3 %) | 0.01821/0.01322 | accepted |
| 1–3+focus | `0cf81ab` (`focus=1`) | Adaptive per-tile rounds (22 planned rounds) | 2,704.0 (-56.0 %) | 0.01525/0.01211 | PASS |
| 4 | `f3aa151` | `focus=1, soften=1` (18 rounds, flake-safe matte smoothing) | 2,230.1 (-63.7 %) | 0.01694/0.01289 | PASS |
| 5a | `0c758cd` | Pre-fix `calm_water=1` (square/flicker bug) | 2,238.4 (-63.6 %) | 0.01405/0.01200 | superseded |
| **5b** | **`c45f71a`** | **Current default (`focus=1, soften=1, calm_water=1`, `6114a6f` fix)** | **2,298.8 (-62.6 %)** | **0.01405/0.01200** | **PASS** |
| 6 | `3f67b5b` | Sub-pixel facets→shade (`wip`, slab-edge flicker in beat03) | — | — | unjudged |

**Current default (`c45f71a`) vs baseline (`3051586`) and `focus=0` (`0cf81ab`):**

| Frame | Start / `f0` / Default, ms | sRGB RMS (start→def) | Lin RMS (start→def) | Neighbour sRGB | Dark-40 % RMS |
|---|---|---|---|---|---|
| beat03_10s (240f) | 903.3 / 593.3 / **387.7** (-57.1 %) | 0.00983→**0.00767** | 0.00550→**0.00452** | 0.01845→**0.01506** | 0.01015→**0.00712** |
| beat03_13_7s (329f) | 910.0 / 610.1 / **394.7** (-56.6 %) | 0.01060→**0.00866** | 0.00669→**0.00585** | 0.01935→**0.01616** | 0.01057→**0.00785** |
| beat06b_31s (744f) | 2,351.2 / 1,161.0 / **909.7** (-61.3 %) | 0.01818→**0.01405** | 0.00953→**0.00812** | 0.02688→**0.02086** | 0.00625→**0.00414** |
| beat12_66s (1584f) | 1,978.1 / 870.1 / **606.8** (-69.3 %) | 0.01365→**0.01145** | 0.01319→**0.01200** | 0.02963→**0.02636** | 0.01384→**0.01119** |

**Harness fault checks (`tools/bench/fault_test.py` on `3051586`):** all four deliberate faults caught — `one_sample_less` (exit 2), `shadow_left_out` (exit 2), `noise_from_prev_frame` (exit 2, determinism failed), `film-renders.txt` active (exit 4, refused before GPU).

### What `auto` gets wrong for good

One 1080×1920 frame (stone tower, snow on dark roofs, rippled water), RMS of 255 against 1,024-sample `exact`:

| Setting | Whole | Sky & moon | Walls & roofs | Water |
|---|---:|---:|---:|---:|
| `exact` 32 / 128 samples | 3.91 / 1.92 | 2.13 / 1.04 | 4.25 / 2.07 | 5.38 / 2.66 |
| `auto` 32 / 128 samples | **3.45** / 2.84 | 2.23 / 2.06 | **3.77** / 3.59 | **4.51** / 3.25 |

At 128 samples `auto` is worse than `exact` (permanent bias, ≤2.1/255 over 8×8 averages): window streaks in water up to +8.5/255 beside a streak; small snow patches on dark roofs 1.4/1.9/2.8 of 255 darker and flatter (visible at 3× side-by-side, likely `soften`, though 5.1 vs 8.3 error at 32 samples); bright edges up to 10/255 from `focus` undersampling. **Rule: `auto` for films, `exact` for references.**

### Streaks of windows in rough water (`calm_water > 1`)

`calm_water = 2` (default in `speed auto`) shares each rough-water pixel's light across neighbours within its roughness blur (σ ≤ 2 px; 0 near objects or in calm water; `≤ 1` stays bit-identical to dot-only). Error and frame-to-frame RMS of 255 (`final` vs 1,024-sample `exact`, 512 for large scene):

| Region | Error before→now | Frame-to-frame before→now |
|---|---|---|
| Window streak in rough water | 4.64→**1.97** | 6.57→**2.42** |
| All water of that frame | 2.27→**1.04** | 3.40→**1.68** |
| Large scene: water / above water | 5.22→**2.70** / 2.24→2.23 | — |
| Tower before moon, rippled water | 4.51→**3.43** | — |

10×10-pixel means still shift nearly as much (1.23→1.16 in the streak): fine grain is gone, a faint slow boil remains.

## Shapes by name against one common field, and tables of constants

RTX 4090, quiet card, `draft`, 1080×1920, medians of 6 frames × 3 interleaved processes (`examples/shapes` vs one `film_distance`; `*` = 1 frame after 2 warm-ups):

| Shapes | At rest: by name / one field | Moving: by name / one field |
|---:|---|---|
| 1 | 54 / 51 ms | 55 / 52 ms |
| 60 | **174** / 2,508 ms | **183** / 2,976 ms |
| 300 | **240** / 31,924 ms `*` | **264** / 39,121 ms `*` |

One named shape costs 6 % more (box test first); above a few shapes, bounding-box culling dominates.

**`static const` tables in a buffer:** 1M threads × 128 indexed `uint4` reads — 64 B: 0.14 ms inline vs 0.07 ms buffer; 1 kB: 0.98 vs 0.12 ms; 4 kB: 4.4 vs 0.21 ms. Tables ≥ 1,024 bytes therefore move into a buffer (`rendom-shader/src/tables.rs`). Scenes that cache reads show no measurable difference, while a 42 kB march table went from GPU timeout to 0.25 s (540×960, 4 samples).

## A picture old against new that differs, and nobody is at fault

One scene with a large distance function that reads two `static const` tables of nine `float4` (`draft`, 540×960), pixels that differ from the unchanged program:

| | `trace` as it is | `trace` written another way, same order of calls |
|---|---:|---:|
| tables as arrays | 0 | 41,212 |
| the same numbers as a `switch` | 33,872 | the same 33,872 |

With such tables the driver lets the picture depend on how the shader is written; the cause is not known. Median difference 1 of 255, along outlines. **So look at it:** that much in a scene that reads tables may come from this; faces that change, or a shift, do not.

## 14. Opening shot: distance formulas vs baked models

Measured 26 December 2026 (`c15f7e4`), RTX 4090, quiet card (`card.py alone`, `tools/bench/realtime_bench.py`), 1080×1920 `final`, median of 5 across 3 moments (M1 = early daylight, M2 = mid daylight, M3 = nightfall) plus a 48-frame continuous sequence.

### Baseline breakdown (monolithic distance function for 10 objects)

| Samples / Variant | M1, ms | M2, ms | M3, ms | Mean, ms | Notes |
|---|---:|---:|---:|---:|---|
| 1 sample | 152.5 (18.0 %) | 165.5 (19.6 %) | 116.9 (5.7 %) | 145.0 | `focus=1, soften=1` |
| 4 samples | 576.1 (14.0 %) | 630.4 (18.1 %) | 423.7 (1.3 %) | 543.4 | |
| 8 samples | 1,093.1 (6.2 %) | 1,246.4 (7.7 %) | 1,002.5 (24.7 %) | 1,114.0 | 8 rounds (`FIRST = 8`) |
| **16 samples** | **1,289.6** (11.5 %) | **1,420.9** (8.3 %) | **1,000.9** (1.4 %) | **1,237.1** | 9 rounds; repeatability **0.06–0.50 %** |
| **32 samples** | **3,125.0** (8.3 %) | **3,454.5** (10.9 %) | **2,333.5** (13.9 %) | **2,971.0** | 18 rounds; repeatability 0.29–4.40 % |
| Empty fields (16s / 32s) | 77.6 / 139.8 | 77.5 / 140.9 | 76.7 / 140.2 | **77.3 / 140.3** | **-93.7 % / -95.0 %** (formulas share) |
| No shadows (16s / 32s) | 281.3 / 707.9 | 288.7 / 754.6 | 231.1 / 559.6 | 267.0 / 674.0 | -79.0 % / -77.8 % |
| No haze/fog (16s / 32s) | 612.7 / 1,730.8 | 823.6 / 2,170.5 | 561.0 / 1,425.2 | 665.8 / 1,775.5 | -46.7 % / -43.7 % (`fog.shafts` traced formulas) |

- **Baseline pass shares (16s, M2 = 1,420.9 ms):** `shadow` **1,121.6 ms (78.9 %)**, `trace` **207.2 ms (14.6 %)**, `surface.film` 40.5 ms (2.9 %), `air` 15.0 ms (1.1 %), `light` 9.0 ms (0.6 %), rest 27.6 ms (1.9 %).
- **Start, packing and writing (16s, `--memory off`):** 1 picture = 1,376.2 ms GPU / 2,256.6 ms wall; 48 pictures = 1,296.0 ms/f GPU / 1,299.2 ms/f loop wall / 1,317.9 ms/f total wall (`gpu_idle` 0.2 %, estimated warm startup 959 ms; cold shader compile 20.0 s). Standalone 16-bit PNG write (10.55 MB/frame): 459 ms/f (1 thread), **114.2 ms/f** (4 threads).
- **Crowding (16s, M2, concurrent processes):** 1 proc = 1,530 ms GPU / 2,349 ms wall (0.41 fps); 2 procs = 4,453 ms GPU (2.9×) / 5,540 ms wall (0.35 fps); 5 procs = 11,564 ms GPU (7.6×) / 13,058 ms wall (0.37 fps).

### After baking all solid forms (`rendom bake form --for --pattern`)

All solid forms baked to triangles (far stairs once; moving colossus head and 5 figures per-frame across 25 frames for 1 s of motion plus M1); dead zero-surface plate removed; lantern glass kept as a tiny 18-line formula (`1.9 ms` total, within `0.34 ms` of mesh). Head v2/v3 uses `--cell 0.20 --keep 0.04 --turn 5` with a tight box and an internal solid core for locked slices, plus a lid-scoped cut-face guard (`!inLid || abs(dot(n, HZ)) > 0.45`) and shadowed inner-core rule (`onCore -> cut = true, n = HZ, free = 0`) in the head shader so zero-gap eyelids stay 100 % clean while the `-0.11°`-grazing nose-to-mouth seam stays unbroken dark stone across the full face.

| Metric (1080×1920, 16 samples unless noted) | Before (formulas) | After v1 (head `0.32 m`) | After v2 (head `0.20 m`, clean seams) | Gain (v2 vs before) |
|---|---:|---:|---:|---:|
| M1 / M2 / M3 warm GPU at **16 samples**, ms | 1,400.6 / 1,582.0 / 1,020.3 | 108.8 / 107.9 / 103.7 | **108.8 / 107.1 / 103.7** *(v2: 108.4)* | **12.9× / 14.8× / 9.8×** |
| M1 / M2 / M3 warm GPU at **32 samples**, ms | 3,043.6 / 3,276.7 / 2,370.4 | 208.0 / 207.7 / 195.9 | — | 14.6× / 15.8× / 12.1× |
| **48-frame run (`--memory off`): steady GPU**, ms/f | 1,296.0 | 107.0 | **115.0** (25f: 111.2) | **11.3×** |
| **48-frame run (`--memory off`): steady loop wall**, ms/f | 1,299.2 | 110.6 (idle 3.3 %) | **119.6** (idle 3.8 %; 25f: 118.0) | **10.9×** |
| **48-frame run (`--memory off`): total wall**, ms/f | 1,317.9 (63.3 s) | 297.0 (14.25 s; 8.95 s load) | **247.0** (11.85 s; 6.11 s load) | **5.3×** |
| 48-frame run (`--memory on`): GPU / loop / total wall, ms/f | — | 109.2 / 112.7 / 302.1 | — | — |
| **Initial bake time (25f moving + static far)** | 0 s | 747.8 s (12.5 min) | **822.3 s (13.7 min)** | one-time |
| **Baked mesh disk footprint (25f + static far)** | 0 MB | 1,352.7 MB (1.32 GB) | **831.2 MB (0.81 GB)** | -38.6 % vs v1 |

- **Where the remaining ~107–115 ms/f (16s) goes (48-frame run):** `surface.film` **39.8 ms (37.2 %)**, `air` **13.8 ms (12.9 %)**, `light` 8.9 ms (8.3 %), `add` 8.0 ms (7.5 %), `read back` 6.9 ms (6.4 %), `ask` 5.7 ms (5.4 %), **`trace` 5.4 ms (5.1 %, 38× faster)**, `camera` 4.6 ms (4.3 %), **`shadow` 4.5 ms (4.2 %, 249× faster)**, rest 9.4 ms (8.8 %). Ray intersection (`trace + shadow`) fell from **1,328.8 ms (93.5 %)** to **9.9 ms (9.3 %)** (**134× faster**).
- **Post-bake fog and shafts (16s, M1, warm clock):** full = **107.4 ms** -> `fog.shafts = 0` = **93.8 ms** (**-13.6 ms**, already under 0.10 s) -> fog removed = **87.9 ms** (**-19.5 ms** total: shafts = 13.6 ms, plain fog = 5.9 ms; vs -580 ms before baking).

### Per-form weighing (M1, 16 samples, interleaved vs all-mesh baseline `~107.4 ms`)

| Form | Isolated formula, ms | As model, ms | Delta, ms | Bake time (1f / 25f) | Tris/frame | MB (1f / 25f) | Mean / 99 % err, mm |
|---|---:|---:|---:|---|---:|---|---|
| Colossus head v2 (`--cell 0.20`, tight box) | 283.4 | 107.4 | +176.0 (2.64×) | 51.2 s / 464.2 s | 388k–411k | 14.9 / 356.3 | 2.24 / 22.9 (`0.03 %` lost) |
| — *(v1 head `--cell 0.32`, superseded)* | *283.4* | *107.4* | *+176.0* | *30.8 s / 389.7 s* | *433k–737k* | *14.1 / 877.8* | *15.9 / 130 (`10.7 %` lost)* |
| Far stairs (static, `--cell 0.04`) | 108.0 | 107.3 | +0.7 (1.01×) | 111.1 s (once) | 1,763k | 54.6 (once) | 0.19 / 1.56 |
| All 5 figures (shared `act`) | 311.2 | 108.3 | +202.9 (2.87×) | 33.6 s / 247.0 s | ~567k | 18.1 / 420.3 | 0.08–0.16 / 0.51–0.68 |
| — coat (5 figures) | 209.9 | 107.6 | +102.3 (1.95×) | 18.4 s / 99.0 s | 251k–283k | 8.95 / 210.8 | 0.12 / 0.60 |
| — hair & lantern frames | 129.3 | 107.4 | +22.0 (1.20×) | 3.1 s / 29.7 s | 45k–52k | 1.73 / 39.5 | 0.16 / 0.68 |
| — skin | 123.6 | 107.0 | +16.6 (1.15×) | 3.2 s / 31.0 s | 59k–68k | 2.22 / 51.5 | 0.16 / 0.65 |
| — legs | 121.6 | 107.1 | +14.5 (1.14×) | 4.3 s / 36.1 s | 77k–103k | 3.24 / 70.8 | 0.16 / 0.65 |
| — shoes | 122.1 | 108.5 | +13.5 (1.12×) | 2.4 s / 26.9 s | 40k–41k | 1.32 / 32.1 | 0.08 / 0.55 |
| — scarf (hero only) | 109.4 | 111.2 | -1.7 (0.98×) | 2.2 s / 24.3 s | 18k–21k | 0.62 / 15.7 | 0.12 / 0.51 |
| Lantern flame (kept formula) | 107.5 | 107.2 | +0.3 (1.00×) | 1.1 s (1f) | 2.6k | 0.07 | 0.21 / 0.64 |

The monolithic baseline (`1,401 ms`) is 3.7× slower than the sum of isolated formulas (`+380 ms`) because sharing one distance shader across all 10 bounding volumes forces every ray through all branches and lowers occupancy.

### Incremental rebuild cost and 20-second (480-frame) shot scaling

Each `.glb` is stamped independently by `rendom bake form`, so editing one form only re-bakes that form:

| Single edit | What re-bakes | 25-frame (1 s) rebuild | 480-frame (20 s) per-frame rebuild | Skeletal / rigid rebuild |
|---|---|---:|---:|---:|
| Full initial bake | far (once) + head + 5 figures (6 parts) | **822.3 s (13.7 min)** | ~3.8 h (13,760 s) | ~196 s (~3.3 min, once) |
| (a) Pose / walk change | 5 figures (`coat, legs, shoes, hair, skin, scarf`) | **247.0 s (4.1 min)** (`9.9 s/f`) | ~79.0 min (4,742 s) | **0 s** (bone tracks only) |
| (b) Coat change only | `coat` only | **99.0 s (1.65 min)** (`4.0 s/f`) | ~31.7 min (1,901 s) | ~18 s (1 rest mesh) |
| (c) Head change only | `head` only | **464.2 s (7.7 min)** (`18.6 s/f`) | ~2.5 h (8,913 s) | ~51 s (1 rigid mesh / 10 rigid slices) |

**What caused the startup load (`8.95 s` v1 / `6.11 s` v2 for 25 frames):**
- v1 (`1,352.7 MB` on disk): `head` = `877.8 MB` (**64.9 %**), 5 figures = `420.3 MB` (**31.1 %**), static `far` = `54.6 MB` (**4.0 %**); minus ~0.96 s warm shader/pipeline init, GLB read + BLAS build took **~8.0 s** (`~169 MB/s`).
- v2 (`831.2 MB` on disk): `head` = `356.3 MB` (**42.9 %**), 5 figures = `420.3 MB` (**50.6 %**), static `far` = `54.6 MB` (**6.6 %**); GLB read + BLAS build took **~5.15 s** (`~161 MB/s`).

**Projected 20-second shot (480 frames at 24 fps, linear scaling from measured rates and 45 MB compacted BLAS / 1M tris from section 13):**

| Approach (480 frames) | Disk size | Mesh + baseline VRAM | Host RAM (load peak) | Startup load time | Steady / total wall (16s) |
|---|---:|---:|---:|---:|---|
| (i) Per-frame baking (v2: `14.25` + `16.81 MB/f`) | **14.96 GB** *(v1: 24.98 GB)* | **~21.5 GB** *(v1: ~28.6 GB, OOM on 24 GB)* | ~15–20 GB | **~91 s** *(v1: ~148 s)* | 120 / **310 ms/f** |
| (ii) Skeletal figures (`~15–25 MB` once) + rigid head/slices (`~15–30 MB` once) + static far (`54.6 MB`) | **~85–110 MB** (**150× less**) | **~0.65 GB** (**33× less**) | ~0.3–0.5 GB | **~1.2–1.5 s** (**65× faster**) | 120 / **123 ms/f** *(sub-100 ms with Step 2 + parallel PNG)* |

- **Visual check (v3, 16s vs frozen formula stills & 24-frame 1 s motion):** M1 RMS 4.08/255 (MAE 0.35), **M2 RMS 1.74/255 (MAE 0.13, p99 2.00)**, **M3 RMS 1.17/255 (MAE 0.13, p99 4.00)**; **1 s motion mean RMS 1.75/255 (max 1.81, temporal error 1.70/255 — 2× lower than v1)**. Eyes are clean and whole with zero seam dots; all locked seams (including the nose-to-mouth seam) are smooth and unbroken across the full face. Remaining named differences: (1) on M1 (loose rotating slices), at the 0.02°-grazing slice 1/2 gap, exact triangle rays pass through to the sun where the formula raymarcher hit its step limit; (2) at the top of the far stairs, exact triangle rays hit the head behind the stair instead of triggering the formula's raymarch-runout sky fallback.


## 15. Twenty-second (480-frame) shot proof

Measured 26 December 2026 (`eb6ca84` + `Quality::for_frame` wide-aspect fix), alone on the RTX 4090 (`card.py alone`), silent, `final` 16 spp (`focus = 1`, `soften = 1`, `fog.shafts = 3.0`, 16-bit PNGs). Scene: 5 skeletal actors sharing one 44-bone glTF model (`427k` tris, `15.53 MB`, distinct paths/phases/paces, 0 per-frame actor meshes), 10 rigid baked slices of a monumental head (`422k` tris total, `15.52 MB`, driven by a rigid motion operator), static baked stair mesh (`1.76M` tris, `57.29 MB`), static backdrop piece tables (`1.08 MB`), and a small flame distance field. Total baked models on disk: **88.34 MB** (`89.98 MB` with tables, shaders, and scene JSON).

### 480-frame (20 s at 24 fps) `final` 16 spp renders

| Format | Steady GPU, ms/f | Steady wall, ms/f | Total wall (incl. load + drain) | Cold load, s | Peak VRAM delta | Peak host RAM | 480 PNGs |
|---|---:|---:|---|---:|---:|---:|---:|
| **1080×1920** (portrait) | **60.05** (`60.35` avg) | **76.83** (`+28.0 %` I/O stall) | **40.39 s** (**84.15 ms/f**) | 2.96 int / ~3.3 ext | **1.66 GB** (`1,703 MiB`) | **1.32 GB** (`1,353 MB`) | 4.87 GB |
| **1920×1080** (wide) | **53.72** (`53.76` avg) | **53.98** (`+0.47 %` overhead) | **29.30 s** (**61.04 ms/f**) | 2.93 int / ~3.3 ext | **1.82 GB** (`1,864 MiB`) | **0.84 GB** (`862 MB`) | 4.85 GB |

- **GPU passes (top, ms/f, portrait / wide):** `surface.film` `16.20 / 12.60`, `read back` `6.88 / 7.35`, `trace` `5.31 / 5.57`, `light` `5.48 / 4.50`, `add` `5.35 / 4.40`, `air` `4.48 / 3.48`, `camera` `3.04 / 2.67`, `ask` `2.87 / 2.41`, **`build skinned mesh` (all 5 actors, 2.14M dynamic tris/f) `2.67 / 2.68`**, `shadow` `1.86 / 1.60`, `soften` `1.62 / 1.85`. Light memory stayed off (`0 B`, film shaders read `moment.tick`); VRAM stayed flat across all 480 frames (`~22.74 GB` free headroom on 24 GB card).
- **Initial first-bake cost (one-time per static/rigged form):** 10 rigid head slices = **19.53 s** wall (`18.70 s` internal sum, `cell = 0.25 m`, `0.86–1.29 mm` mean error on slices 1–9, `5.67 mm` on slice 0); static stair = **110.7 s** (`cell = 0.04 m`, `0.19 mm` mean error); single skeletal actor = **15.18 s** (`3.77 s` coat + lining, `10.65 s` remaining body/scarf parts, `0.31 s` animation + GLB write). Total first bake = **~145.4 s** (`2.4 min`) once for the entire 20 s shot.
- **Disk write-back note:** On the portrait 480-frame run, flushing 4.87 GB of 16-bit PNGs to a nearly full NVMe drive (~25 GB free) hit an OS write-back stall (`write_wall_sum = 242.9 s`, `finisher_send_ms = 10.50 s`), raising steady wall from `60.05` to `76.83 ms/f` and host RAM from `0.84` to `1.32 GB`. On the wide run right after, the same 4.85 GB wrote cleanly (`write_wall_sum = 21.5 s`, `finisher_send_ms = 3.3 ms`, `53.98 ms/f` wall vs `53.72 ms/f` GPU). Plan ~5 GB of scratch per 20 s of 16-bit PNGs (~15 GB/min).

### Real edit-to-first-picture rebuilds (`1920×1080`, `final` 16 spp, `card.py alone`)

Every edit was applied to real scene/geometry sources, re-baked as required, rendered to a fresh `1920×1080` `final` 16 spp PNG at frame `240f`, and checked for a real pixel diff against baseline:

| Edit | Bake, s | First PNG (`rendom frame`), s | Total wall, s | Verified diff vs baseline (8-bit scale) |
|---|---:|---:|---:|---|
| **(a) Pose** (`phase` `0.0 → 0.50`) | **0.00** | **1.56** (`55.7 ms` GPU) | **1.60** | 4,615 px > 1/255, max 176/255, RMS 1.58 |
| **(b) Coat** (hem `-14 cm`, flare `+8 cm`, full skeletal re-bake) | **15.18** (`4.07` coat+write) | **1.50** (`53.5 ms` GPU) | **16.73** | 9,660 px > 1/255, max 179/255, RMS 1.75 |
| **(c) Head** (`+5 %` radius + ridge, all 10 rigid slices re-baked) | **21.03** (`20.18` int sum) | **1.55** (`53.5 ms` GPU) | **22.61** | 225,203 px > 1/255, max 172/255, RMS 7.94 |

### 20-second 24 fps live preview (`rendom play --quality draft --samples 2 --seconds 20`, 0 files written)

| Format | Shown / Dropped | Film / Shown fps | Avg GPU, ms | Avg draw, ms | First frame, ms | VRAM delta | Files written |
|---|---:|---:|---:|---:|---:|---:|---:|
| **540×960** (portrait draft) | **480 / 0** | 24.00 / **23.95** | **12.87** | **22.07** | 54.0 | 805 MiB | **0** |
| **960×540** (wide draft, run 1) | 437 / 43 | 24.00 / 21.79 | **12.74** | **21.78** | 57.0 | 768 MiB | **0** |
| **960×540** (wide draft, run 2) | **480 / 0** | 24.00 / **23.92** | **13.34** | **22.37** | 52.9 | — | **0** |

Run 1 of wide draft hit a transient Windows desktop present stall (43 dropped frames despite `21.78 ms` avg draw, half the `41.67 ms` 24 fps budget); run 2 held **480 shown / 0 dropped** at `22.37 ms` avg draw (`13.34 ms` GPU).

### Forecast vs Measured (where forecasts were wrong)

| Metric | Earlier forecast | Measured | Verdict |
|---|---|---|---|
| Peak GPU VRAM (`final`) | `0.65 GB` | **1.66 GB** (portrait) / **1.82 GB** (wide) | **Wrong (2.6–2.8× too low).** Forecast counted static film/mesh footprint only and omitted ~1.0–1.2 GB of active 2-in-flight frame, hit/ray, readback, and 5 dynamic skinned BLAS buffers. (`draft` play used `0.75–0.79 GB`.) |
| Cold load time | `1.2–1.5 s` | **1.4–1.5 s** (`rendom frame`, 1 f) · **2.93–2.96 s** int / **~3.3 s** ext (`rendom render final`, 480 f) | **Half-right; 2× too low for 480-frame batch.** Matches single-frame preview, but 480-frame batch adds ~1.5 s of per-frame identity hashing and job-queue setup before frame 0. |
| Head geometry re-bake | `~51 s` | **19.53 s** initial / **21.03 s** edit (all 10 slices); **22.61 s** to first PNG | **Too pessimistic (2.4–2.6× faster than forecast).** Tight per-slice boxes at `cell = 0.25 m` baked in ~1.4–3.4 s/slice; editing one slice takes ~2 s. |
| Coat geometry re-bake | `~18 s` | **15.18 s** full skeletal actor (`4.07 s` coat+write); **16.73 s** to first PNG | **Close (slightly faster).** Full actor CPU rebuild beat forecast by ~16 %; caching unchanged body parts would drop coat edits to ~5.6 s to first PNG. |
| Pose change rebuild | `0 s` bake | **0.00 s** bake; **1.60 s** cold to first `1920×1080` PNG | **Confirmed.** Zero baking; cold process startup dominates single-still turnaround (`55.7 ms` GPU). |
| Wide `1920×1080` CLI support | Assumed working | Refused on `eb6ca84` (`quality.wrong_shape`) | **Bug found and fixed.** `Quality::named` hardcoded `[1080, 1920]` / `[540, 960]`; added `Quality::for_frame(scene.frame)` across `render`, `play`, and `still`. |
| 480-frame steady wall overhead | Assumed GPU-bound | **0.47 %** wide (`53.98` vs `53.72 ms/f`), **28.0 %** portrait (`76.83` vs `60.05 ms/f`) | **Hidden I/O trap.** 4.87 GB of 16-bit PNGs in 30–40 s can trigger NVMe write-back stalls when disk free space is tight (~25 GB free). |

### Look v2 re-time (4 distinct skeletal characters + closed head core) and cost of +1 distinct character

Re-timed 26 December 2026 on `b9438ec`, portrait `1080×1920`, `final` 16 spp (`card.py alone`), after upgrading the shot from 5 copies of one skeletal model to **4 distinct skeletal characters** (hero with straighter clean coat + inner lining: `285k` tris, `10.45 MB`; woman in long dress: `119k` tris, `4.39 MB`; child: `83k` tris, `3.12 MB`; lantern carrier with handheld lamp: `111k` tris, `4.10 MB`), adding a **closed inner head core** (`90k` tris, `2.96 MB`, baked once in `4.02 s`), tightening outer-silhouette rims, and grounding feet directly to stair tread height (`97.84 MB` total baked models on disk). Temporary PNG sequences were written to a secondary HDD scratch drive (`~40 MB/s` sustained), which dominated wall time during these runs while GPU time stayed isolated.

| Run (`1080×1920`, `final` 16 spp, `0f..48f` daylight→nightfall) | Steady GPU, ms/f | Steady wall (HDD PNG out), ms/f | Total wall, ms/f (s) | Cold load, s | Peak VRAM delta | Peak host RAM |
|---|---:|---:|---|---:|---:|---:|
| **4 distinct chars** (ABBA mean of 2 runs) | **77.54** (`76.59` / `78.49`) | 281.2 (`269.5` / `292.9`) | 327.2 (`15.71 s`) | 1.49 / 2.07 | **1,676 MiB (1.64 GB)** | 1,214 MB |
| **3 distinct chars** (ABBA mean of 2 runs) | **74.80** (`75.68` / `73.93`) | 267.1 (`280.3` / `253.9`) | 329.4 (`15.81 s`) | 3.60 / 1.86 | **1,559 MiB (1.52 GB)** | 1,824 MB |
| **72-frame (3 s) clip** (4 chars, `0f..72f`) | **73.56** | 233.2 | 272.8 (`19.64 s`) | 1.80 | **1,652 MiB (1.61 GB)** | 1,215 MB |

- **Why `0f..48f` GPU (`77.54 ms/f`) exceeds the 480-frame average (`60.05 ms/f`):** `0f..48f` is 82 % daylight (`surface.film = 22.78 ms/f`, `air = 10.78 ms/f` vs `16.20` and `4.48 ms/f` averaged over the mostly-night 480-frame shot). Single night stills (`120f`, `240f`) measured **63.47 ms** and **65.54 ms** GPU (`+3–5 ms/f` above v1 from distinct character meshes + closed head core).
- **Measured cost of ONE additional distinct skeletal character** (`3 → 4` distinct characters, adding a `110,608`-triangle, 44-bone character with handheld prop, ABBA interleaved on `0f..48f`):
  - **Bake time:** **9.65 s** (all 3 extra characters: `7.33–12.54 s`, mean `9.84 s`)
  - **Disk size:** **+4.10 MB** (extra characters: `3.12–4.39 MB`)
  - **Peak VRAM delta:** **+117 MiB (+122.7 MB)** (`1,559 → 1,676 MiB`)
  - **Steady GPU delta:** **+2.74 ms/f** (`74.80 → 77.54 ms/f`, of which `skin + dynamic BLAS build` is only **+0.24 ms/f**; the rest is tracing and shading the added character's pixels).
- **Scratch I/O note:** Writing `10.9 MB` 16-bit PNGs to a spinning HDD bottlenecks wall time at `~233–293 ms/f` (`~40 MB/s`) regardless of GPU speed; fast NVMe scratch is needed to keep steady wall near GPU time (`~54–78 ms/f`).

## 16. Lazy moment loading on multi-frame baked meshes

Measured 26 December 2026 on RTX 4090 (24,564 MiB, driver 617.42), alternating baseline (`9808fa7`) vs lazy moment loading (`Mesh::read_moments` + zero-copy GLB binary slice + parallel unique-mesh read) on the 6-part walking figure scene (`25` baked moments per `.glb`, `420 MB` total across 6 `.glb` files, `1080×1920`, `final` `16 spp`).

- **Card condition (rough — desktop load present):** `card.py alone` waited `600 s` without acquiring `util <= 12 %` because desktop background apps held idle GPU utilization at `31–42 %` (`330–360 MHz`), with `0` other engine seats active. Measurements therefore ran under `card.py use` (`nvidia-smi` before: `37 %`, `40 °C`, `4,415 MiB`, `360 MHz`; after: `100 %`, `44 °C`, `4,945 MiB`, `1,740 MHz`) and should be re-stamped via `card.py alone` once desktop load is quiet.
- **Bit-identity:** `100 %` bit-for-bit identical PNG SHA-256 across all `20/20` single-frame pairs (`306f` and `318f`), all `4/4` sub-range PNGs (`306f..310f`), and all `24/24` full-sequence PNGs (`306f..330f`), preserving exact full-sequence `bounds`.

| Workload (`1080×1920`, `final` 16 spp, `420 MB` / 25-moment `.glb` set) | Baseline (`9808fa7`) wall (med / p95), ms | Lazy moments wall (med / p95), ms | GPU (old -> new med / p95), ms | Speedup |
|---|---:|---:|---:|---:|
| Single-frame cold start (`rendom frame --at 306f`, 20 alternating pairs, external wall) | `3,094.1` / `3,269.0` | **`771.1`** / **`858.4`** | `43.7/65.3` -> `37.6/43.3` | **`4.01×`** |
| Single-frame cold start (internal `wall_ms`, 20 alternating pairs) | `2,973.6` / `3,112.1` | **`692.2`** / **`768.7`** | `43.7/65.3` -> `37.6/43.3` | **`4.30×`** |
| 4-frame sub-range (`rendom render final --range 306f..310f`, 3 alternating pairs, external wall) | `3,320.6` | **`1,129.5`** | — | **`2.94×`** |
| Full 24-frame sequence (`rendom render final --range 306f..330f`, 3 alternating pairs, external wall) | `4,278.0` | **`3,172.9`** | `1,133.7` -> `1,043.5` | **`1.35×`** |

- **Against Blender EEVEE Next (`1,843 ms`) & Cycles OptiX (`2,820 ms`) on the same scene:** single-frame cold start drops well below the `< 1.0 s` target (`692 ms` internal / `771 ms` external vs `2,998 ms` before), reversing the Scene 4 cold-start loss into a **`2.39×` win over EEVEE Next** and **`3.66×` win over Cycles OptiX**.
