# Fair Comparison: RENDOM vs Blender (Cycles OptiX & EEVEE Next) and Unreal

Measured on **RTX 4090 (24,564 MiB)**, Windows 11, driver `617.42`, quiet card (recorded `nvidia-smi` before: `1 %` GPU util, `39 °C`, `3,859 MiB`; after: `4 %` GPU util, `47 °C`, `3,997 MiB`), NVMe scratch (`> 77 GB` free throughout; temporary PNG sequences deleted immediately after each run).

**Short answer (internal timing measurement — see §1.1 caveats before any public claim):** On steady `1080×1920` sequence rendering, draft preview fps, and GPU VRAM across all three flat-painted triangle/skeletal/per-frame-mesh scenes (including the opening shot), **RENDOM is 5.5×–11.5× faster than EEVEE Next (Vulkan) and 10.7×–24.7× faster than Cycles (OptiX GPU)** while using **1.5×–3.2× less VRAM**. On a 46,938-stone PBR tower with reflections and volumetric fog (Scene 3), **EEVEE Next beats RENDOM by 1.26× at equal sample count** (`350.4` vs `440.8 ms/f`) and ties at equal grain (`451.6` vs `440.8 ms/f`), while RENDOM beats Cycles OptiX by **4.0× (equal spp) / 13.8× (equal grain)**. On **warm interactive single-still edits (`1080×1920`, `final`, checked 16-bit PNG)**, the persistent `rendom serve` daemon (resident GPU meshes, compacted BLASes, pictures, and shaders) now delivers S1 Opening pose, camera, colour-value, and object/lamp edits in **`277–290 ms` median wall (`64–68 ms` GPU)** — beating EEVEE Next warm (`435–463 ms`) by **1.5×–1.7×** and Cycles OptiX warm (`908–1,869 ms`) by **3.3×–6.7×** while staying bit-for-bit SHA-256 identical to cold `rendom frame`; cold one-shot `rendom frame` CLI still pays startup per call, and RENDOM still **loses cold startup on heavy per-frame mesh sequences** (Scene 4, where RENDOM eagerly loads all 25 frames for a 1-frame render). Every win, every loss, its cause, and its next step are listed below.

### 1.1 Scope & Caveats (Not for Public Use Until Both Are Resolved)

1. **S1 Opening pictures are NOT identical — what each side actually computes:**
   - **RENDOM** computes the full film scene: 4 GPU-skinned 44-bone characters, 10 rigid head slices + core, 1.76M-tri stair, custom procedural stair light-patch shader (`ar02_st.slang`), procedural head surface shader (`stoneP`), volumetric fog + god-ray shafts (`fog.shafts = 3.0`), procedural red-gradient sky shader, 2–3 px screen-space rim/outlines, and 16-bit PNG encoding.
   - **Blender (EEVEE Next & Cycles)** computes the same exported geometry, camera, lights, and 4 animated armatures, with flat emission/diffuse materials + Fresnel rim + GPU-compositor Sobel outlines and 8-bit PNG encoding — **without** RENDOM's stair light patches, **without** volumetric fog/shafts, **without** the red sky gradient, and with simplified head shading. S1 is therefore an **internal timing benchmark**, not a proof of identical pictures at higher speed (in fact RENDOM is doing *more* shading/fog work on S1 while still running faster, whereas S2/S3/S4 match pixel look much more closely).
2. **Why headless EEVEE Next preview is `4.71 fps` (`212.5 ms/f`) on S1 — breakdown of what is timed:**
   - The preview benchmark drives Blender headlessly via `s.frame_set(i)` + `bpy.ops.render.render(write_still=False)` at `540×960`, 2 spp (NOT an interactive GUI viewport loop).
   - **File writing:** `0 ms` (`write_still=False`). By contrast, full `1080×1920` steady frames spend **`~121.6 ms/f`** on synchronous 8-bit PNG encoding (`439.1 ms/f` total vs `317.5 ms/f` render-only on S1; `~128 ms/f` on S2; `~137 ms/f` on S4).
   - **Per-frame CPU armature/depsgraph + compositor + headless render overhead:** On S1 (`212.5 ms/f` at `540×960` 2 spp), EEVEE's actual GPU draw of flat triangles is only a small fraction; the bulk of the `212.5 ms` is Blender's per-frame CPU armature deformation of 4 characters (`598k` tris across 44 bones each) + scene depsgraph update (`~115–180 ms/f`, cf. static S2 at `97.9 ms/f` with zero armatures and S4 at `196.1 ms/f` swapping `567k` per-frame meshes) plus full headless `render.render` setup and GPU Sobel compositor execution on every frame.
   - An interactive Blender GUI viewport (skipping the compositor and full render-pipeline teardown) would report a higher viewport fps than `4.71 fps`, though CPU armature evaluation on 4 high-poly rigs still bounds interactive playback. Treat `4.71 fps` strictly as **headless `render(write_still=False)` throughput**, not interactive viewport FPS.

---

## 1. Setup, Fairness Controls, and Unreal Status

- **Engines tested:**
  - **RENDOM** (`main`, release binary, `final` `1080×1920` 16-bit PNGs written asynchronously on NVMe; `play` `540×960` draft 2 spp real window).
  - **Blender 4.5.9 LTS** (portable, headless `--background --factory-startup`, user preferences never touched; zero Blender/Cycles code in this repository):
    - **Cycles (OptiX GPU):** RTX 4090 OptiX device only, `use_persistent_data = True`, `compositor_device = 'GPU'`, `use_adaptive_sampling = True` (`adaptive_threshold = 0.015`). On flat scenes (`bounces = 0`), quantization runs in the GPU compositor (`DiffDir` + `IndexMA` -> `ColorRamp CONSTANT`) and unused Combined denoising is disabled. On PBR Scene 3 (`max_bounces = 2`), `OPTIX` GPU denoiser is enabled (`+26.7 ms/f`; diagnostic verification caught Blender 4.5.9's factory-startup default `denoising_use_gpu = False`, which otherwise ran OpenImageDenoise on CPU for `~3,000 ms/f`).
    - **EEVEE Next (Vulkan):** Launched with `--gpu-backend vulkan` (measured `4.3×` faster cold start than OpenGL: `3.5 s` vs `15.0 s`), `compositor_device = 'GPU'`, `ShaderNodeShaderToRGB -> ColorRamp(CONSTANT)` on flat scenes; raytracing + bounded froxel mist volume on PBR Scene 3.
    - *Version note:* Blender 4.5.9 LTS was the portable build installed on the test machine; newer Blender 5.x releases were not downloaded or timed here.
  - **Unreal Engine 5:** **Not installed** on this machine (awaiting explicit owner approval and disk budget). Every exported scene folder includes a complete, self-contained `unreal/` bundle (`README.md`, `actors.tsv`, `camera.tsv`, `lights.tsv`, `tones.tsv`, `verify_points.tsv`, `build_unreal.py`) ready to run inside Unreal Editor 5.4/5.5+ as soon as Unreal is installed. Its column is left blank below for this reason.
- **Measurement protocol:** 3 alternating rounds per scene (`Round 1: R -> C -> E`, `Round 2: C -> E -> R`, `Round 3: E -> R -> C`) alone on the card; all reported times and VRAM deltas are the **3-round median**. Repeatability across rounds stayed within `1–3 %`.
- **Output format caveat:** RENDOM `final` writes **16-bit PNGs** (`~10.5 MB/f`) overlapped on background CPU threads; Blender writes **8-bit PNGs** (`~0.5–1.5 MB/f`, `compression = 15`) synchronously (`~100–135 ms/f`). Both steady render+PNG wall time and render-only/GPU time are reported separately so neither side hides I/O cost.

---

## 2. The Four Scenes & 20-Point Geometry/Camera/Light Agreement

All four scenes were exported on CPU (`tools/compare/export_scene.py`, zero GPU use), built into EEVEE Next and Cycles `.blend` files (`tools/compare/build_blender.py`), and verified at 20 world/screen reference points (`verify_points.json`, `max_world_err <= 0.25 mm`, `max_uv_err <= 5e-7`):

| # | Scene (`1080×1920`) | Geometry & look | Frames | 20-pt verify (EEVEE / Cycles) | Max world / UV err | Unreal bundle |
|---|---|---|---:|---|---|---|
| **S1** | **Opening as models** | 4 distinct 44-bone skeletal characters (`598k` tris), 10 rigid head slices + core (`512k` tris), static stair (`1.76M` tris), backdrop pieces; flat painted + silhouettes + 2–3 px rim + key/lamp/fog | 48 | `20/20` / `20/20` | `0.031 mm` / `4.0e-7` | Ready (`unreal/`) |
| **S2** | **Baked triangle set** | 6 baked `.glb` triangle meshes (`~1.5M` tris total), key sun + warm point lamp + sky; exact 3-step flat painted tones | 48 | `20/20` / `20/20` | `0.244 mm` / `1.9e-7` | Ready (`unreal/`) |
| **S3** | **Stone tower by lake** | 46,938 procedural slate/rock stones, rippled lake plane, glowing window panes, moon disc, key + rim light, night sky, bounded ground mist; PBR lit look | 48 | `20/20` / `20/20` | `0.009 mm` / `2.4e-7` | Ready (`unreal/`) |
| **S4** | **Moving figure (1 mesh/frame)** | 6-part walking figure baked as one `.glb` mesh per picture (`~567k` tris/f, `420 MB` total across 25 frames), ground plane, key + point lamp; exact 3-step flat painted tones | 24 | `20/20` / `20/20` | `0.0002 mm` / `2.3e-7` | Ready (`unreal/`) |

---

## 3. Equal-Look & Equal-Grain Calibration (vs Own 256-spp Reference)

Side-by-side `1080×1920` stills (RENDOM | Cycles OptiX | EEVEE Next) were visually inspected and matched across all four scenes (including disabling light-tree diffuse emission on flat sky backdrops in Cycles so `DiffDir` carries no spurious backdrop noise, and using a bounded height-falloff mist volume in Scene 3 so sunlight and night sky stay unattenuated).

Grain is measured objectively as **sRGB RMS (0–255 scale)** against each renderer's own `256 spp` reference, reporting both **whole-frame RMS** and **worst 64×64-tile RMS** (`480` tiles across `1080×1920`):

| Scene | RENDOM (`spp`: whole / worst 64×64 / p95 tile) | EEVEE Next (`spp`: whole / worst 64×64 / p95 tile) | Cycles OptiX (`spp`: whole / worst 64×64 / p95 tile) | Calibrated equal-grain spp (`R / E / C`) |
|---|---|---|---|---|
| **S1 Opening** | `16 spp`: **0.88 / 3.40 / 1.65** (`32`: `0.62 / 1.86`) | `32 spp`: **1.04 / 4.93 / 2.20** (`16`: `2.36 / 10.60`) | `16 spp`: `2.99 / 20.17 / 6.89` · `128 spp`: **1.33 / 9.29 / 3.01** | **`16 / 32 / 128`** *(also timed `16 / 16 / 16`)* |
| **S2 Baked Tri** | `16 spp`: **0.66 / 3.06 / 1.31** | `16 spp`: **0.54 / 2.85 / 1.15** | `16 spp`: `2.54 / 10.78 / 5.52` · `128 spp`: **0.92 / 4.06 / 2.19** | **`16 / 16 / 128`** *(also timed `16 / 16 / 16`)* |
| **S3 Stone Tower** | `32 spp`: **1.34 / 3.60 / 2.62** | `64 spp`: **0.65 / 3.98 / 1.23** (`32`: `1.00 / 6.19`) | `32 spp`: `2.16 / 9.33 / 4.12` · `128 spp`: **1.13 / 4.84 / 2.24** | **`32 / 64 / 128`** *(also timed `32 / 32 / 32`)* |
| **S4 Figure 24f** | `16 spp`: **0.52 / 2.43 / 1.24** | `16 spp`: **0.36 / 2.23 / 0.88** | `16 spp`: `1.67 / 14.05 / 3.81` · `128 spp`: **0.73 / 5.68 / 1.65** | **`16 / 16 / 128`** *(also timed `16 / 16 / 16`)* |

**Why Cycles needs more samples on flat-toned scenes:** RENDOM (`film_light`) and EEVEE Next (`ShaderNodeShaderToRGB`) apply the flat-tone step **inside each sample** before accumulation, smoothly anti-aliasing step boundaries at `16 spp`. Cycles has no `ShaderToRGB` node (and OSL toon shaders force CPU execution), so flat quantization runs in the GPU compositor **after** accumulation on `DiffDir`: tiny Monte Carlo variance near a step edge (`0.18` / `0.55`) flips whole pixels discontinuously between bands. Adding `CompositorNodeDenoise` on `DiffDir` reduced S2/S4 `16 spp` worst-tile error from `10.8–14.0` to `6.2–6.9`, still above RENDOM/EEVEE's `2.2–3.1`. We therefore report **both equal-spp and equal-grain** timings below.

---

## 4. Winner-by-Winner Results (3-Round Alternating Medians, Quiet RTX 4090)

### 4.1 Cold Start, Steady Sequence (48f / 24f), Preview FPS, and Peak VRAM

| Scene | Metric | RENDOM | Blender EEVEE Next (Vulkan) | Blender Cycles (OptiX GPU) | Unreal Engine 5 | Winner & Margin |
|---|---|---:|---:|---:|---|---|
| **S1 Opening** *(48f, flat)* | Start to first PNG (cold) | **1,642 ms** (`81 ms` GPU) | 2,521 ms | 3,549 ms | — *(not installed)* | **RENDOM** (`1.54×` vs EEVEE, `2.16×` vs Cycles) |
| | Steady / frame — equal spp (`16/16/16`, PNG out) | **79.6 ms/f** (`77.2` GPU) | 439.1 ms/f (`317.5` render) | 853.6 ms/f (`754.9` render) | — *(not installed)* | **RENDOM** (`5.52×` vs EEVEE, `10.73×` vs Cycles) |
| | Steady / frame — equal grain (`16/32/128`, PNG out) | **79.6 ms/f** | 475.9 ms/f | 1,245.6 ms/f | — *(not installed)* | **RENDOM** (`5.98×` vs EEVEE, `15.66×` vs Cycles) |
| | Total 48f wall / frame (incl. load + PNG drain) | **122.1 ms/f** (`5.86 s`) | 487.6 ms/f (`23.4 s`) | 918.5 ms/f (`44.1 s`) | — *(not installed)* | **RENDOM** (`3.99×` vs EEVEE, `7.53×` vs Cycles) |
| | Preview fps (`540×960`, 2 spp, 0 disk I/O) | **23.5 locked / 54.5 uncapped** (`8.2 ms` GPU) | 4.71 fps (`212.5 ms/f`) | 1.85 fps (`541.1 ms/f`) | — *(not installed)* | **RENDOM** (`11.6×` vs EEVEE, `29.5×` vs Cycles) |
| | Peak GPU VRAM delta | **1,505 MiB** (`1.47 GB`) | 3,378 MiB (`3.30 GB`) | 3,918 MiB (`3.83 GB`) | — *(not installed)* | **RENDOM** (`2.24×` less vs EEVEE, `2.60×` vs Cycles) |
| **S2 Baked Tri** *(48f, flat)* | Start to first PNG (cold) | **753 ms** (`35 ms` GPU) | 1,736 ms | 2,525 ms | — *(not installed)* | **RENDOM** (`2.30×` vs EEVEE, `3.35×` vs Cycles) |
| | Steady / frame — equal spp (`16/16/16`, PNG out) | **36.6 ms/f** (`34.7` GPU) | 314.5 ms/f (`186.6` render) | 380.5 ms/f (`261.7` render) | — *(not installed)* | **RENDOM** (`8.61×` vs EEVEE, `10.41×` vs Cycles) |
| | Steady / frame — equal grain (`16/16/128`, PNG out) | **36.6 ms/f** | 314.5 ms/f | 902.8 ms/f | — *(not installed)* | **RENDOM** (`8.61×` vs EEVEE, `24.70×` vs Cycles) |
| | Total 48f wall / frame (incl. load + PNG drain) | **49.3 ms/f** (`2.37 s`) | 347.7 ms/f (`16.7 s`) | 427.8 ms/f (`20.5 s`) | — *(not installed)* | **RENDOM** (`7.05×` vs EEVEE, `8.68×` vs Cycles) |
| | Preview fps (`540×960`, 2 spp, 0 disk I/O) | **23.7 locked / 128.7 uncapped** (`3.2 ms` GPU) | 10.22 fps (`97.9 ms/f`) | 18.93 fps (`52.8 ms/f`) | — *(not installed)* | **RENDOM** (`6.8×` vs Cycles, `12.6×` vs EEVEE) |
| | Peak GPU VRAM delta | **1,160 MiB** (`1.13 GB`) | 2,989 MiB (`2.92 GB`) | 3,664 MiB (`3.58 GB`) | — *(not installed)* | **RENDOM** (`2.58×` less vs EEVEE, `3.16×` vs Cycles) |
| **S3 Stone Tower** *(48f, PBR+fog)* | Start to first PNG (cold) | **1,054 ms** (`426 ms` GPU) | 1,401 ms | 3,018 ms | — *(not installed)* | **RENDOM** (`1.33×` vs EEVEE, `2.86×` vs Cycles) |
| | Steady / frame — equal spp (`32/32/32`, PNG out) | 440.8 ms/f (`438.5` GPU) | **350.4 ms/f** (`225.3` render) | 1,769.5 ms/f (`1,624.7` render) | — *(not installed)* | **EEVEE Next** (`1.26×` faster than RENDOM; RENDOM `4.01×` vs Cycles) |
| | Steady / frame — equal grain (`32/64/128`, PNG out) | **440.8 ms/f** | 451.6 ms/f | 6,097.6 ms/f | — *(not installed)* | **RENDOM / EEVEE tie** (`1.02×` vs EEVEE; `13.83×` vs Cycles) |
| | Total 48f wall / frame (incl. load + PNG drain) | 456.3 ms/f (`21.9 s`) | **373.9 ms/f** (`17.9 s`, 32 spp) | 1,801.1 ms/f (`86.5 s`, 32 spp) | — *(not installed)* | **EEVEE Next** at 32 spp (`1.22×`); **tie** at equal grain |
| | Preview fps (`540×960`, 2 spp, 0 disk I/O) | **23.6 locked / 40.6 uncapped** (`18.6 ms` GPU) | 14.50 fps (`69.0 ms/f`) | 12.54 fps (`79.8 ms/f`) | — *(not installed)* | **RENDOM** (`2.80×` vs EEVEE, `3.24×` vs Cycles) |
| | Peak GPU VRAM delta | **1,848 MiB** (`1.80 GB`) | 4,085 MiB (`3.99 GB`) | 3,802 MiB (`3.71 GB`) | — *(not installed)* | **RENDOM** (`2.06×` less vs Cycles, `2.21×` vs EEVEE) |
| **S4 Figure 24f** *(24f, flat)* | Start to first PNG (cold) | 2,998 ms (`30 ms` GPU) | **1,843 ms** | 2,820 ms | — *(not installed)* | **EEVEE Next** (RENDOM **loses** `1.63×` vs EEVEE, `1.06×` vs Cycles) |
| | Steady / frame — equal spp (`16/16/16`, PNG out) | **36.7 ms/f** (`32.2` GPU) | 422.9 ms/f (`286.2` render) | 525.0 ms/f (`390.4` render) | — *(not installed)* | **RENDOM** (`11.53×` vs EEVEE, `14.31×` vs Cycles) |
| | Steady / frame — equal grain (`16/16/128`, PNG out) | **36.7 ms/f** | 422.9 ms/f | 852.1 ms/f | — *(not installed)* | **RENDOM** (`11.53×` vs EEVEE, `23.23×` vs Cycles) |
| | Total 24f wall / frame (incl. load + PNG drain) | **155.0 ms/f** (`3.72 s`) | 491.8 ms/f (`11.8 s`) | 619.4 ms/f (`14.9 s`) | — *(not installed)* | **RENDOM** (`3.17×` vs EEVEE, `4.00×` vs Cycles) |
| | Preview fps (`540×960`, 2 spp, 0 disk I/O) | **23.2 locked / 116.7 uncapped** (`3.6 ms` GPU) | 5.10 fps (`196.1 ms/f`) | 5.53 fps (`180.8 ms/f`) | — *(not installed)* | **RENDOM** (`21.1×` vs Cycles, `22.9×` vs EEVEE) |
| | Peak GPU VRAM delta | **1,750 MiB** (`1.71 GB`) | 2,560 MiB (`2.50 GB`) | 3,528 MiB (`3.45 GB`) | — *(not installed)* | **RENDOM** (`1.46×` less vs EEVEE, `2.02×` vs Cycles) |

### 4.2 Edit-to-New-Picture Turnaround (Moved Object, Moved Lamp, Changed Colour -> `1080×1920` PNG)

Every edit was verified to change real pixels (`3,399` to `1,338,088` pixels `> 1/255`). Because headless CLI tools restart per call whereas an interactive session keeps the scene resident in VRAM, **both cold CLI turnaround and warm in-session turnaround** are shown side by side:

| Scene | Edit (`px > 1/255` verified) | RENDOM cold CLI (`gpu_ms`) | EEVEE Next warm / cold | Cycles OptiX warm / cold | Unreal | Winner (warm interactive / cold CLI) |
|---|---|---:|---:|---:|---|---|
| **S1 Opening** | Moved object (`far +1.2 m`) | 1,628 ms (`80 ms`) | **463 ms** / 2,521 ms | 1,869 ms / 3,549 ms | — | **EEVEE warm** (`3.52×` vs RENDOM CLI) · **RENDOM cold** (`1.55×`) |
| | **Moved lamp** (`key + lamp0`) | 1,670 ms (`85 ms`) | **435 ms** / 2,521 ms | 1,826 ms / 3,549 ms | — | **EEVEE warm** (`3.84×` vs RENDOM CLI) · **RENDOM cold** (`1.51×`) |
| | Changed colour *(shader edit in S1)* | 2,174 ms (`81 ms`) | **449 ms** / 2,521 ms | 908 ms / 3,549 ms | — | **EEVEE warm** (`4.84×`) & **Cycles warm** (`2.39×`) · **RENDOM cold** (`1.16×`) |
| **S2 Baked Tri** | Moved object (`stone +1.5 m`) | 750 ms (`35 ms`) | **332 ms** / 1,736 ms | 801 ms / 2,525 ms | — | **EEVEE warm** (`2.26×` vs RENDOM CLI) · **RENDOM cold** (`2.32×`) |
| | **Moved lamp** (`key_light` rot) | 758 ms (`36 ms`) | **320 ms** / 1,736 ms | 793 ms / 2,525 ms | — | **EEVEE warm** (`2.37×` vs RENDOM CLI) · **RENDOM cold** (`2.29×`) |
| | Changed colour *(JSON knob)* | 760 ms (`37 ms`) | **311 ms** / 1,736 ms | 374 ms / 2,525 ms | — | **EEVEE warm** (`2.45×`) & **Cycles warm** (`2.03×`) · **RENDOM cold** (`2.28×`) |
| **S3 Stone Tower** | Moved object (`stone +3.0 m`) | 1,063 ms (`425 ms`) | **378 ms** / 1,401 ms | 1,865 ms / 3,018 ms | — | **EEVEE warm** (`2.81×` vs RENDOM CLI) · **RENDOM cold** (`1.32×`) |
| | **Moved lamp** (`key_light` rot) | 1,064 ms (`436 ms`) | **356 ms** / 1,401 ms | 1,929 ms / 3,018 ms | — | **EEVEE warm** (`2.99×` vs RENDOM CLI) · **RENDOM cold** (`1.32×`) |
| | Changed colour *(JSON knob)* | 1,064 ms (`430 ms`) | **354 ms** / 1,401 ms | 1,888 ms / 3,018 ms | — | **EEVEE warm** (`3.01×` vs RENDOM CLI) · **RENDOM cold** (`1.32×`) |
| **S4 Figure 24f** | Moved object (`coat +0.6 m`) | 3,119 ms (`32 ms`) | **287 ms** / **1,843 ms** | 512 ms / 2,820 ms | — | **EEVEE wins BOTH** (`10.9×` warm, `1.69×` cold); **Cycles wins BOTH** (`6.1×` / `1.11×`) |
| | **Moved lamp** (`key_light` rot) | 3,039 ms (`31 ms`) | **276 ms** / **1,843 ms** | 519 ms / 2,820 ms | — | **EEVEE wins BOTH** (`11.0×` warm, `1.65×` cold); **Cycles wins BOTH** (`5.9×` / `1.08×`) |
| | Changed colour *(JSON knob)* | 3,000 ms (`33 ms`) | **275 ms** / **1,843 ms** | 511 ms / 2,820 ms | — | **EEVEE wins BOTH** (`10.9×` warm, `1.63×` cold); **Cycles wins BOTH** (`5.9×` / `1.06×`) |

*(Warm `rendom serve` update — quiet RTX 4090, driver `617.42`, `nvidia-smi` before: `2 %` util, `41 °C`, `3,137 MiB`; after: `4 %` util, `41 °C`, `3,134 MiB`; 7-run medians on S1 Opening `1080×1920` `final` `16 spp` checked 16-bit PNG, bit-for-bit SHA-256 identical to cold `rendom frame`, `0` shaders compiled, `0` unchanged meshes loaded, `0` static BLASes rebuilt):*

| Scene | Warm `rendom serve` edit (`1080×1920` `final` 16 spp) | RENDOM warm `serve` median (p95) | GPU time | Verified changed pixels | vs EEVEE warm (`435–463 ms`) / Cycles warm (`908–1,869 ms`) |
|---|---|---:|---:|---:|---|
| **S1 Opening** | Pose / track edit (`hero.phase`, `woman.phase`) | **277.2 ms** (`318.6 ms`) | `63.8 ms` | `448,482 px` | **RENDOM warm** (`< 0.30 s`; `1.57×–1.67×` faster than EEVEE warm) |
| | Camera edit (`pos.x`, `vfov`) | **277.2 ms** (`326.4 ms`) | `67.6 ms` | `2,073,582 px` | **RENDOM warm** (`< 0.30 s`; `1.57×–1.67×` faster than EEVEE warm) |
| | Colour value edit (`looks.*.values.colour`) | **277.2 ms** (`322.7 ms`) | `64.1 ms` | `1,676,121 px` | **RENDOM warm** (`1.62×` faster than EEVEE warm, `3.28×` vs Cycles warm) |
| | Moved object + lamp (`far +1.2 m`, `lamp0.place`) | **289.7 ms** (`318.8 ms`) | `65.2 ms` | `539,870 px` | **RENDOM warm** (`1.50×–1.60×` faster than EEVEE warm, `6.3×–6.5×` vs Cycles warm) |

*(Note: `rendom watch` inherits the exact same resident GPU mesh/BLAS/shader/picture cache automatically; cold one-shot `rendom frame` CLI calls still pay process + device + asset startup per call, while inside an already-open `rendom play` window JSON edits hot-reload in ~1 draft frame, `8–25 ms`.)*

---

## 5. Every Loss, Its Root Cause, and One Concrete Next Step

| # | Loss | Where & By How Much | Root Cause | One Concrete Next Step |
|---|---|---|---|---|
| **1** | **Warm single-still edit -> PNG (object, lamp, colour)** | **Fixed on S1 Opening (`rendom serve`):** warm edit-to-checked-PNG median is now **`277–290 ms`** (`64–68 ms` GPU; `< 0.30 s`), beating EEVEE warm (`435–463 ms`) by **1.5×–1.7×** and Cycles warm (`908–1,869 ms`) by **3.3×–6.7×**. Cold one-shot `rendom frame` CLI still pays `750–3,119 ms`. | Previously `rendom frame` exited after each still, paying `700–2,970 ms` of Vulkan device init, pipeline restore, `.glb` parsing, and BLAS building to draw a `30–85 ms` frame. | **Implemented:** `rendom serve` (JSON-lines persistent engine) and `rendom watch` now keep Vulkan device, compiled shaders, `.glb` meshes, compacted static BLASes, skins, pictures, and runner buffers resident in VRAM. Next: extend warm-serve benchmarks to S2–S4 and trim remaining JSON/open CPU overhead (`~85 ms`) toward `~150 ms`. |
| **2** | **Cold start & cold CLI edits on per-frame mesh sequences** | Scene 4 (`24f` baked figure): RENDOM (`2,998–3,119 ms`) loses to **both** EEVEE (`1,843 ms`, **1.63× slower**) and Cycles (`2,820 ms`, **1.06× slower**). | `rendom-mesh` eagerly reads, parses, and builds Vulkan BLASes for all 25 moments (`420 MB` of `.glb`) even when `rendom frame --at 306f` only needs frame `306`. | Lazy-load only the moment node(s) referenced by `--at` / `--range` in `rendom-mesh`, cutting Scene 4 single-frame cold startup from `~3.0 s` to `~0.6–0.8 s`. |
| **3** | **Steady per-frame render on multi-bounce PBR + fog stone tower** | Scene 3 (`46,938` stones, 32 spp): RENDOM (`440.8 ms/f`, `438.5 ms` GPU) loses to EEVEE Next (`350.4 ms/f`, `225.3 ms` render) by **1.26×** at equal spp (tied at equal grain: `440.8` vs `451.6 ms/f`). | With `bounces = 2`, RENDOM runs 54 dispatches each of `trace` (`129.7 ms`), `air` (`96.8 ms`), `shadow` (`66.3 ms`), `light` (`50.2 ms`), `ask` (`47.4 ms`), and `surface.stone` (`29.5 ms`); EEVEE Next rasterizes into screen-space buffers + froxel fog. | Add a direct-plus-mirror bounce path (skipping diffuse secondary `air` and `shadow` passes on rough matte stone while keeping water reflections), targeting `< 250 ms/f`. |
| **4** | **Shader-embedded colour edit penalty** | Scene 1 colour edit: RENDOM cold (`2,174 ms`) is `+546 ms` slower than a JSON edit (`1,628 ms`), losing to EEVEE warm (`449 ms`, **4.84×**) and Cycles warm (`908 ms`, **2.39×**). | Scene 1 hardcoded its scarf flat red inside a `.slang` surface shader rather than a `looks.<name>.values` buffer knob, forcing Slang-to-SPIR-V + Vulkan pipeline recompilation on edit. | Move all flat-tone palette colours and rim tints into `looks.<name>.values` uniform parameters so changing any colour compiles zero shaders (matching Scenes 2–4). |

---

## 6. Why RENDOM Wins Where It Wins

1. **Flat-painted triangle & skeletal sequences (S1, S2, S4 — 5.5×–11.5× over EEVEE, 10.7×–24.7× over Cycles):** RENDOM's single-queue Vulkan compute ray-query pipeline + GPU skeletal skinning (`2.7 ms` for all 4 characters) + adaptive early-stop focus sampling (`80 ms/f` on S1, `37 ms/f` on S2/S4) evaluates flat tones per sample with zero G-buffer/compositor round-trip and overlaps 16-bit PNG encoding on worker threads. Blender pays per-frame CPU armature deformation (`~180 ms` in EEVEE, `~450 ms` in Cycles on S1), synchronous PNG write (`~100–135 ms/f`), and post-accumulation compositor quantization in Cycles.
2. **Draft live preview (S1–S4 — 2.8×–29.5× higher uncapped fps):** `rendom play --quality draft --samples 2` holds `24 fps` film time with `0` dropped frames on all four scenes (`3.2–18.6 ms` GPU; `40.6–128.7 fps` uncapped), whereas headless `540×960` 2-spp Blender achieves `4.7–14.5 fps` (EEVEE Next) and `1.85–18.9 fps` (Cycles OptiX).
3. **VRAM footprint (1.5×–3.2× smaller across all 4 scenes):** Compacted Vulkan BLASes and lean compute buffers keep RENDOM at `1.13–1.80 GB` peak delta vs `2.50–3.99 GB` (EEVEE Next) and `3.45–3.83 GB` (Cycles OptiX).
