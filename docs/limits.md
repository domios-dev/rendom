# Engine Limits: Weight, Picture, and Floor

Measured alone on a quiet desktop RTX 4090 (24 GB VRAM) and a laptop RTX 4090 (16 GB VRAM), one axis at a time, using the rerunnable ladder in `tools/limits/` (`py -m tools.limits.run --quick` finishes in under 15 minutes). All frame times below are steady-state GPU milliseconds per frame (excluding PNG readback where noted).

## Executive Summary (One-Page Map)

- **Native 4K `fast` floor:** Brought down from **10.5 ms** (`49ad508`) to **3.93 ms** minimal / **5.77 ms** 2-family world with 64k terrain, soft area shadows, and bounce (`011f2eb`, packed 32 B `FastHit` + 24 B `FastShown` + 4 B MSAA metadata + indirect tile/edge dispatch, PSNR 67.5–70.6 dB, max diff `1/255`). Leaves **~10.8 ms** inside a 16.6 ms (60 fps) 4K budget for world geometry, foliage, volumetric air, and painted look.
- **Triangles & copies:** Single static mesh scales flat through **32M triangles** in `fast` (`3.9 ms` @ 1080p, `13.1 ms` @ 4K before Step 2) via Cluster-LOD meshlets (`<= 0.5 px` error) and in `final` (`128.6 ms` @ 1080p). Box copies scale flat to **1,000,000 copies** (`8.9 ms` `fast`, `134.8 ms` `final`). Hardware-instanced `Build::Copies` of a 4k-tri mesh runs **10,000 copies (40M tris)** in `10.4 ms` `raster vis` at 4K; **50,000 cutout trees** need frustum/cell culling and distance LODs/voxels (now landing in `main`).
- **Rigged characters & lights:** **64 moving 44-bone characters** (3.2M posed tris) draw in `5.8 ms` `fast` / `133.5 ms` `final` (1080p). **2,048 active lamps** draw in `4.1 ms` `fast` / `230.8 ms` `final` (1080p) via tiled light clustering.
- **World scale (fixed):** Before `c313721`, curved landscapes over `1–4 km` showed dark shadow/ambient hatching in `fast` (self-hit caps of 2 cm / 8 cm) and closed low-poly smooth meshes showed black shadow-terminator triangles in `fast` and `final`. After scaling offsets to float32 ULP + pixel/triangle scale and applying Hanika smooth-terminator shift, **100 m to 40 km** worlds render cleanly at `3.8–4.1 ms` (`fast`) and `143–145 ms` (`final`).
- **Live distance functions vs baked meshes:** Baked meshes beat live SDFs on every solid (`1.09×` for 1 stone, `2.0×` for 10 stones, **`22–23×`** for 100 stones in `look`/`final`; `fast` does not draw unbaked solid fields). Live distance/volumetric evaluation wins decisively on **smoke/fog** (**`11–14×` faster** than opaque proxy cards: `12.0 ms` vs `165.3 ms` at 4K `fast`).
- **Hard limits that fail today:** Cloth rigs fail above `2,048` tris (`8,192` hits `cloth.rig`); dust/particles cap at `8M` points (`16M` refused by `render.too_many_points`); film length caps at `44,739` s (`~12.4 h`, `i32` tick overflow at `45,000` s); `final` has no subsurface scattering, hair curves, refractive caustics, thin-fabric transmission, or emissive-absorptive VDB fire/smoke.

---

## Part A: Weight Ladder (Desktop RTX 4090, 24 GB vs Laptop RTX 4090, 16 GB)

| Axis | Last good (`fast` 1080p) | `fast` 4K | `final` 1080p | Laptop 4090 (`fast` / `final` 1080p) | First break / ceiling & cause |
|---|---|---|---|---|---|
| Single model triangles (`tri_one`) | `32M` (`3.9 ms`) | `32M` (`13.1 ms`*) | `32M` (`128.6 ms`) | `1M` (`5.1 ms`), `4M` (`40.6 ms`) / `190 ms` | Cluster-LOD keeps `fast` flat; VRAM/upload at `>32M` on 16 GB |
| Different models (`diff_models`) | `2,048` (`8.9 ms`) | — | `2,048` (`129.1 ms`) | `1,024` (`7.1 ms` / `196.9 ms`) | Linear draw & BLAS build growth past `2,048` unique meshes |
| Box copies (`copies`) | `1,000,000` (`8.9 ms`) | — | `1,000,000` (`134.8 ms`) | `256k` (`7.6 ms` / `242.0 ms`) | CPU table build & TLAS instance upload past `1M` |
| Mesh copies (`mesh_copies`) | `1,024` (`8.9 ms`), `4,096` (`25.7 ms`) | `10,000 × 4k` (`10.4 ms` vis) | `4,096` (`146.1 ms`) | `1,024` (`11.3 ms` / `218.0 ms`) | Unculled `raster vis` vertex throughput past `40M` instanced tris |
| Visible vs total (`vis_vs_total`) | `32M` (`3.6 ms`) | — | `32M` (`117.1 ms`) | — | Frustum & BVH culling keep off-screen geometry near free |
| Sub-pixel triangles (`tiny_tris`) | `16M` (`3.3 ms`) | `16M` (`12.6 ms`*) | `16M` (`72.5 ms`) | `100k` (`4.8 ms` / `112.5 ms`) | Cluster-LOD collapses sub-pixel meshlets before raster |
| Rigged people (`rigged`) | `64 × 44b × 50k` (`5.8 ms`) | — | `64 × 44b × 50k` (`133.5 ms`) | — | Dynamic BLAS refit + skinning scales cleanly through 64 actors |
| Lights with shadow (`lights`) | `2,048` (`4.1 ms`) | — | `2,048` (`230.8 ms`) | `256` (`6.7 ms` / `274.5 ms`) | Light grid keeps `fast` flat; `look` (`463.8 ms`) slows on 64 spp |
| Texture size (`tex_size`) | `16,384²` (`3.6 ms`) | — | `16,384²` (`120.4 ms`) | — | VRAM & PNG decode time; single texture lookup stays flat |
| Texture count (`tex_count`) | `512` (`4.8 ms`) | — | `512` (`137.5 ms`) | — | CPU decode + texel buffer upload grows with count |
| See-through layers (`seethrough`) | `128` (`3.5 ms`, opaque**) | — | `128` (`197.4 ms`) | `16` (`5.3 ms` / `219.3 ms`) | `fast` had no cutout alpha until `7d148d1`; `final` linear in depth |
| Fog & dust (`fog_dust`) | `500k` (`7.8 ms`), `2M` (`20.3 ms`) | `500k` (`32.2 ms`*) | `2M` (`182.3 ms`) | — | Hard cap `render.too_many_points` at `16M` dust points |
| Cloth (`cloth`) | `2,048` tris (`3.5 ms`) | — | `2,048` tris (`84.1 ms`) | `512` (`5.1 ms` / `126.7 ms`) | Hard failure `cloth.rig` (`exit 6`) at `8,192` tris |
| Rigid bodies (`rigid`) | `8,000` (`4.3 ms`) | — | `8,000` (`146.0 ms`) | — | Simulation bake time dominates; GPU draw stays flat |
| Live SDF forms (`sdf_forms`) | `not drawn` in `fast` | — | `16` (`261 ms`), `64` (`988 ms`) | — | `look` hits `9,078 ms` at 256 SDFs; always bake solids |
| World scale (`world_size`) | `40 km` (`3.9 ms`, clean) | — | `40 km` (`143.1 ms`, clean) | — | Fixed in `c313721`; previously hatched in `fast` past `1–4 km` |
| Edit-to-picture (`load_edit`) | Warm `3.3 ms` (`16M`) | — | Warm `124.9 ms` (`16M`) | — | Shader cache & resident mesh cache keep warm edits instant |
| Film length (`film_length`) | — | — | `44,739 s` (`34 ms` dry) | — | Hard `clock.outside` (`i32` tick overflow) at `45,000 s` |

\*Pre-Step-2 4K `fast` measurements (`7065e21`, ~10.4 ms baseline floor). After Step 2 (`011f2eb`), subtract ~4.5–6.4 ms from 4K `fast` floor.  
\*\*Measured on `7065e21` prior to MASK cutout support (`7d148d1`).

### 4K `fast` Floor Progression (Quiet Card ABBA, Excl. PNG Readback)

| Scene (3840×2160 `fast`) | Main `49ad508` | Step 1 `b19ca0a` | Step 2 `011f2eb` | Total Speedup | Visual Parity (`011f2eb` vs Step 1) |
|---|---:|---:|---:|---:|---|
| `floor_min_4k` (ground + stone + sky) | `9.471 ms` | `8.581 ms` | **`3.925 ms`** | **2.41×** (`-5.55 ms`) | `67.51 dB`, max `1/255`, `0.00% > 1` |
| `floor_world_4k` (64k terrain + 12 pillars + soft shadow + bounce) | `10.490 ms` | `9.136 ms` | **`5.765 ms`** | **1.82×** (`-4.73 ms`) | `70.59 dB`, max `1/255`, `0.00% > 1` |

Pass breakdown on `floor_world_4k` (`2369be4` -> `011f2eb`): `resolve hits` `3.47 -> 0.53 ms` (`6.6×`), `surface.mesh` `1.55 -> 0.57 ms` (`2.7×`), `fast shade` `2.26 -> 1.80 ms` (`1.25×`), `finish u8` `0.69 ms`, `bloom` `0.26 ms`.  
Additional Step 2 pixel-parity checks (`011f2eb` vs `2369be4`): `one4` f300 `71.90 dB`, `one4` f410 `71.72 dB` (max `1/255`), rough rock `67.86 dB`, skinned character `67.31 dB` (max `1/255`), water `59.58 dB` (`MAE 0.0066/255`).

### Live Distance Function vs Baked Model (`sdf_vs_baked`, Visually Verified)

| Case | `fast` 1080p (live / baked) | `look` 1080p (live / baked) | `final` 1080p (live / baked) | Winner & Note |
|---|---|---|---|---|
| 1 solid stone | not drawn / `4.2 ms` | `273.0 / 256.5 ms` (`1.06×`) | `142.4 / 131.1 ms` (`1.09×`) | **Baked** (`fast` skips unbaked fields) |
| 10 solid stones | not drawn / `4.2 ms` | `540.4 / 312.2 ms` (`1.73×`) | `271.1 / 141.4 ms` (`1.92×`) | **Baked** (~2× faster in `look`/`final`) |
| 100 solid stones | not drawn / `4.7 ms` | `6,455.9 / 291.2 ms` (**`22.2×`**) | `3,184.8 / 137.4 ms` (**`23.2×`**) | **Baked** (22–23× faster) |
| Melting forms | not drawn / `3.7 ms` | `170.9 / 231.0 ms` | `94.9 / 104.3 ms` | **Live** only during active blend; bake once solid |
| Smoke (volumetric vs proxy cards) | `3.7 / 39.6 ms` (`4K: 12.0 / 165.3 ms`) | `147.5 / 335.2 ms` | `80.5 / 288.8 ms` | **Live** (**11–14× faster** in `fast`, 2.3–3.6× in `look`/`final`) |
| Fog (volumetric vs cards) | `3.7 / 3.9 ms` (`4K: 15.3 / 18.5 ms`) | `256.7 / 327.7 ms` | `132.3 / 164.6 ms` | **Live** (faster & artifact-free) |

### 50,000 Trees + 1,000,000 Plants Bottleneck (`fast`, Pre-Culling Baseline)

1. **`Build::Copies` of `Build::Mesh` CPU fallback** previously exploded CPU/VRAM (`box_rows` path); hardware-instanced `pipe_mesh_instanced` fixed the CPU stall, leaving `raster vis` at `10.4 ms` for 10k × 4k-tri trees (40M tris) at 4K.
2. **Cutout `alphaMode: MASK`** (`7d148d1`) added real leaf silhouettes & shadows; coarse 16-texel mip floor prevents distant canopy disappearance.
3. **`casts: false` unlit TLAS explosion:** 1.05M non-casting grass instances inflated TLAS build 14× until `set_skip_unlit` skipped unused unlit TLAS builds.
4. **Recommendation:** GPU cell/frustum culling + distance LODs (near twigs -> mid clusters -> far impostors/micro-voxels) are required to fit 50k trees + 1M plants inside 16.6 ms at 4K.

### Dense forest shadow micromap spike (AE-251)

One 14,704-triangle spruce on a desktop RTX 4090, driver 617.42, using Vulkan four-state opacity micromaps. The standalone ray-query benchmark used 40 quiet-card observations per variant after one GPU second of warm-up. It compared four 1024 × 1024 binary shadow masks per case.

| Alpha sampling | Plain BLAS GPU ms median / p95 | Micromap GPU ms median / p95 | Shader candidates before → after | Changed mask pixels |
|---|---:|---:|---:|---:|
| Base mip | 1.162 / 1.555 | 1.027 / 1.281 | 9.69M → 2.01M | 0 / 4,194,304 |
| Mixed mips | 1.336 / 1.566 | 1.197 / 1.476 | 9.71M → 3.27M | 0 / 4,194,304 |

The mixed-mip GPU build took 0.113 ms for the micromap and 0.433 ms for its BLAS, versus 0.394 ms for the plain BLAS. The uncompressed allocation grew from 1,031,936 to 2,104,576 bytes per model. The level-four classification accepted 60.9% of micro-triangles as transparent across the tested mips and left the rest unknown. The validation covers binary shadow queries from one model with no authored voxel payload.

Parked. Cutting about two-thirds of shader candidates saved about 10% at the median and 6% at p95, at a cost of about 1 MiB per model and an additional device capability. The separate dense-forest forced-opaque test lowered primary shade from 29.80 to 1.56 ms by letting rays terminate on leaf cards earlier, including where an alpha-tested ray would pass through. That experiment measures a different shadow result, so its saving cannot be attributed to cheaper candidate shading.

---

## Part B: Hard Picture Verdicts (1080p `final` vs `fast`, Seen by Eye)

| # | Subject | Verdict | One-Line Reason |
|---|---|---|---|
| 1 | Skin close-up | **No** | No subsurface scattering (opaque Lambert+GGX); backlit ear and terminator read hard/plastic. |
| 2 | Long hair and fur | **No** | No hair curves or Marschner BSDF; relies on flat cards. |
| 3 | Water surface, wave, splash | **Passes at a distance** | Rippled water plane looks good; waves/splashes lack refraction and foam. |
| 4 | Glass: refraction & caustics | **No** | No transmission/refraction or caustics; `BLEND` is binary cutout only. |
| 5 | Brushed metal & car paint | **Passes at a distance** | With `film.rules: 2`, `fast` traces what stands near polished metal and goes over to room or sky light between roughness 0.25 and 0.45. Anisotropy and clearcoat are missing in both. |
| 6 | Thin fabric backlit | **No** | No thin-surface diffuse transmission; backlit cloth reads dark opaque grey. |
| 7 | Dense foliage | **Passes at a distance** | Cutout cards and dappled shadows work (now in `fast` too via `7d148d1`); lacks leaf translucency. |
| 8 | Fire and smoke | **No** | Dust points are additive-only (blow out to white); volumetric froxels/ribbons now handle fog/plumes, not blackbody fire. |
| 9 | Snow and wet ground | **Good** | Built-in `wet_slate`, `snowy_slate`, and `falling_snow` hold up cleanly in `final` and `fast`. |
| 10 | Dark room by one candle | **Good** | `final` (`speed:auto`, 32 spp) holds smooth indirect bounce with low grain; `fast` crushes deep indirect darks. |
| 11 | Big city view at night | **Good** | Glowing panes, haze, bloom, and wet street reflections render cleanly in `final` (`457 ms`) and `fast` (`5.6 ms`). |
| 12 | Sharp mirror | **Passes** | With `film.rules: 2`, `fast` reflects things outside the picture, textures, lamps, leaves and bodies with the light of the direct view (2.3 ms p95 for a quarter of a 4K picture). One reflected segment: a mirror in a mirror or behind glass shows no scene; haze is even fog only. |
| 13 | Text (3D & flat sign) | **Good** | `final` draws crisp SDF letters + shadows; `fast` draws only the bounding box unless baked to mesh. |
| 14 | Motion blur & DoF (thin) | **Good** | `final` gives clean stochastic DoF and motion blur on thin rods; `fast` has neither. |
| 15 | Fine lines (flicker clip) | **Passes at a distance** | `final` (32 spp) holds 1.2 px pickets steady; `fast` (4× MSAA, no temporal AA) crawls with moire in motion. |

**Pool raster depth (AE-234).** At 11.9 hours, a 51.2 m pool with 512 × 512 cells produced one `fast` pixel outside the 1 mm surface tolerance. At 320 × 180, the pixel at column 48, row 1 (zero-based) differed from `Water::at` by 24.955 mm vertically. The other 46,150 pool pixels were within tolerance. The cause remains open.

---

## Part C: Edge in Making (Asset Workshop Summary)

From completed asset-workshop runs (chair, lantern, football, carved column, quadruped):
- **Structured hard-surface props** (chair, lantern, football): **1–3 workshop turns (~10–25 min)**, `8k–45k` tris, bevels and UV maps clean on first or second round.
- **High-relief sculptural & organic forms** (carved column relief, articulated quadruped): **4–8 turns (~40–90 min)**, `60k–250k` tris; main workshop bottlenecks were thin-feature remesh collapse, smooth-normal terminator artifacts on low-poly cages (now fixed in `c313721`), and rig/cloth penetration on rapid limb motion.

---

## Ten Edges Worth Moving (Ranked by Film Gain vs Work)

| Rank | Edge | Current Limit | Suggested Cure | Expected Gain for Films | Effort |
|---:|---|---|---|---|---|
| 1 | **Temporal AA / Upscaler inputs in `fast`** | 4× MSAA flickers on thin twigs/pickets; native 4K leaves ~10 ms for world + style | Emit reversed-Z depth, unjittered motion vectors (rigid, skinned, copies, sky), Halton jitter, reactive mask; hook TAAU / FSR 3.1 / optional Streamline DLSS | **~2× 4K pixel budget** (1440p -> 4K) + eliminates fine-line/foliage flicker | Medium |
| 2 | **GPU Frustum/Cell Culling + Far Foliage LOD** | 10k × 4k trees = `10.4 ms` `raster vis` at 4K; 50k trees exceed 16.6 ms | GPU cell culler + indirect draw + far micro-voxels/impostors (in progress) | Unlocks **50k trees + 1M plants** at 60 fps 1080p / 30–60 fps 4K | Medium |
| 3 | **Backlit Thin Fabric & Leaf Translucency** | Backlit cloth & foliage read dark opaque (`No` / `Passes`) | Two-sided wrapped diffuse transmission term (`translucency` scalar on `Surface`) | Huge realism jump for curtains, cloaks, and backlit forest canopies | Small |
| 4 | **Subsurface Scattering (Skin Close-Up)** | Hard plastic terminator on close-up faces (`No`) | Screen-space separable SSS blur on skin-flagged pixels in `fast` + random-walk/Burley in `final` | Unlocks believable character close-ups | Medium |
| 5 | **Single-Bounce Specular Reflections in `fast`** | Done under `film.rules: 2` | One traced segment with the shared hit shading (`surroundings.slang`) | Clean mirrors and polished metal in realtime `fast` | Small |
| 6 | **Cloth Triangle Limit (`cloth.rig` at 8,192 tris)** | Fails hard at `8,192` tris (`2,048` max) | Lift/streamline cloth constraint solver buffers & batching to `>= 16k` tris | Flowing coats, banners, and curtains without coarse faceting | Small |
| 7 | **Glass Transmission & Simple Caustics** | Binary 0.5 cutout only; no refraction (`No`) | Thin-glass Fresnel alpha + screen-space refraction in `fast`; dielectric BSDF in `final` | Believable windows, bottles, lanterns, and water splashes | Medium |
| 8 | **Baked `Build::Letters` Mesh Path in `fast`** | `fast` draws opaque box for unbaked SDF text | Auto-extrude glyph contours to cached mesh on load in `fast` | Sharp signs, titles, and inscriptions in realtime `fast` | Small |
| 9 | **Emission + Absorption Fire/Smoke Shader** | Additive dust blows out to white (`No`) | Add optical-depth absorption + blackbody emission ramp to froxel/ribbon air | Credible torches, campfires, and dark smoke plumes | Medium |
| 10 | **Hair Curves / Strand Primitives** | Cards only (`No`) | Ribbon/curve BLAS geometry + Kajiya-Kay / Marschner shading | Believable close-up hair and animal fur | High |

---

## Rerunning the Ladder

```sh
# Quick repeatability pass (< 15 min)
python -m tools.limits.run --exe target/release/rendom.exe --out out/limits --quick

# Full 4K fast floor ABBA comparison (old vs new)
python -m tools.limits.fast_floor_bench --old path/to/old/rendom.exe --new path/to/new/rendom.exe --out out/limits
```

*(Note: Part D head-to-head Blender timing rows and upscaler motion/depth outputs were parked for the final film-readiness cutoff so the verified 4K floor reduction could land cleanly first.)*
