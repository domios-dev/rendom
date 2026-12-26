# References: Engine Architecture and Scene Layout

Sources checked on disk under `../art-engine-refs/` (shallow clones, never inside this repository), plus our earlier Python/OpenGL program and scene-layout papers. Every licence notice below is verified from the repository's licence file.

## Summary Table

| # | Project | Commit (`HEAD`) | Licence (from repo file) | Commercial code reuse |
|---|---|---|---|---|
| 1 | `EmbarkStudios/kajiya` (archived) | `9fdec0f074f9f822d395f9cfd041b58749e32303` | MIT OR Apache-2.0 (`kajiya/LICENSE-MIT`, `kajiya/LICENSE-APACHE`) | **YES** (excluding `ngx_dlss`) |
| 2 | `kvark/blade` | `1c7ed041cb24b707ed84fb986df366e36425989c` | MIT (`blade/LICENSE`) | **YES** |
| 3 | `NVIDIAGameWorks/Falcor` | `759aad033ff610fb0d82c74f7e0a508d0096d5f2` | BSD 3-Clause (`Falcor/LICENSE.md`); excludes linked NVIDIA SDKs | **YES** (core Falcor only; **NO** for linked DLSS/RTXGI/RTXDI/NRD) |
| 4 | `blender/cycles` | `7c48cb71e997a022595910549ab6c5a8bb6c0e8d` | Apache-2.0 default + compatible BSD-3/MIT/Zlib files (`cycles/LICENSE`, `cycles/src/doc/license/SPDX-license-identifiers.txt`) | **YES** |
| 5 | `mmp/pbrt-v4` | `b606ad9939ba076952c99e3a1a3e0a5d10f37fd9` | Apache-2.0 (`pbrt-v4/LICENSE.txt`) | **YES** |
| 6 | `gfx-rs/wgpu` | `a0c9d51b7b2e08407b077462542eecdcc1e4a934` | MIT OR Apache-2.0 (`wgpu/LICENSE.MIT`, `wgpu/LICENSE.APACHE`) | **YES** |
| 7 | `bevyengine/bevy` (`crates/bevy_render`) | `d2fc31555b83946e641488450dc06eb7e3c47538` | MIT OR Apache-2.0 (`bevy/LICENSE-MIT`, `bevy/LICENSE-APACHE`) | **YES** |
| 8 | `BVE-Reborn/rend3` (archived) | `d088a841b0469d07d5a7ff3f4d784e97b4a194d5` | MIT OR Apache-2.0 OR Zlib (`rend3/LICENSE.MIT`, `rend3/LICENSE.APACHE`, `rend3/LICENSE.ZLIB`) | **YES** |
| 9 | `linebender/vello` | `b14c41d4efb5aa1127c8509366185559cbd08720` | MIT OR Apache-2.0 (`vello/LICENSE-MIT`, `vello/LICENSE-APACHE`) | **YES** |
| 10 | `ash-rs/ash` | `262b731dca440eba411f2abd70cbfc3c7edec0d2` | MIT OR Apache-2.0 (`ash/LICENSE-MIT`, `ash/LICENSE-APACHE`) | **YES** |
| 11 | `Traverse-Research/gpu-allocator` | `fc22df05140b15ed6d764beabd12a1b807011bc5` | MIT OR Apache-2.0 (`gpu-allocator/LICENSE-MIT`, `gpu-allocator/LICENSE-APACHE`) | **YES** |
| 12 | `Rust-GPU/rust-gpu` (sparse) | `d61f8dea6da90c68b5c88b64d943e78ddbdcd03f` | MIT OR Apache-2.0 (`rust-gpu/LICENSE-MIT`, `rust-gpu/LICENSE-APACHE`) | **YES** |
| 13 | `shader-slang/slang` | `1b2fae8b08db25bf11f6c51d3d51a0ba1612a40c` | Apache-2.0 WITH LLVM-exception (`slang/LICENSE`; third-party notices in `slang/LICENSES`) | **YES** |
| 14 | `mitsuba-renderer/mitsuba3` | `a000d03bd0a5c2efb0faf085b784ffc5cc488b98` | BSD 3-Clause + inbound enhancement grant (`mitsuba3/LICENSE`) | **YES** (note: published enhancements grant upstream a perpetual licence) |
| 15 | Old engine (ours) | Read-only snapshots (not git repos) | Internal / owner-owned | **YES** (ideas/contracts; sources are read-only) |

## Part 1: Projects Checked

### 1. EmbarkStudios/kajiya (archived)
- **Commit:** `9fdec0f074f9f822d395f9cfd041b58749e32303`
- **Licence:** Dual-licensed MIT OR Apache-2.0 (`kajiya/LICENSE-MIT`, `kajiya/LICENSE-APACHE`). **Commercial code reuse: YES** (do not take `kajiya/crates/lib/ngx_dlss`, which wraps proprietary NVIDIA DLSS).
- **Taken:** Three-tier split (`gpu` → `graph` → `render`), keeping BLAS/TLAS inside `gpu` and all pass implementations as modules inside `render` (`kajiya-backend/src/vulkan/ray_tracing.rs`, `kajiya-rg/src/graph.rs`, `kajiya/src/world_renderer.rs`); builder-based per-frame render graph with `Temporal` handles, `SimpleRenderPass` binding sugar (`kajiya-rg/src/hl.rs`), automatic barriers, per-pass GPU timestamps (`vulkan/profiler.rs`), and stale-entry pipeline cache invalidation (`pipeline_cache.rs`).
- **Left & why:** Real-time GI/denoising (`rtdgi.rs`, `ircache.rs`, `taa.rs`, `rtr.rs`: temporal smearing/flicker unacceptable for offline films); flat `shader_prepper` concatenation without `#line` (`shader_compiler.rs`: breaks file:line diagnostics); `turbosloth` async runtime and archived Rust-GPU shader split (build fragility).

### 2. kvark/blade
- **Commit:** `1c7ed041cb24b707ed84fb986df366e36425989c`
- **Licence:** MIT (`blade/LICENSE`). **Commercial code reuse: YES**.
- **Taken:** Thin GPU surface with BLAS/TLAS refit+build (`blade-graphics/src/traits.rs`), calibrated per-pass GPU timestamps, and GPU crash breadcrumbs (`blade-graphics/src/vulkan/command.rs`); struct-driven shader bindings (`blade-macros/src/shader_data.rs`) and transitive `#include` dependency tracking (`blade-asset/src/lib.rs`).
- **Left & why:** WGSL text concatenation dumping `_failure.wgsl` (`blade-render/src/shader.rs`: WGSL lacks `#line`, losing user file:line); multi-backend portability (`gles`, `metal`, WebAssembly/Android/XR: Windows 11 + RTX 4090 comes first); real-time ReSTIR approximations (`blade-render/src/render/mod.rs`).

### 3. NVIDIAGameWorks/Falcor
- **Commit:** `759aad033ff610fb0d82c74f7e0a508d0096d5f2`
- **Licence:** BSD 3-Clause (`Falcor/LICENSE.md`), **explicitly excluding** linked third-party NVIDIA SDKs listed at the bottom of `Falcor/LICENSE.md`: DLSS, RTXGI, RTXDI, and NRD. **Commercial code reuse: YES for core Falcor (BSD-3-Clause); NO for DLSS/RTXGI/RTXDI/NRD passes without accepting NVIDIA's separate SDK licences.**
- **Taken:** `Optional` and `Persistent` render-graph output flags (`RenderGraph/RenderPassReflection.h`); Slang compilation, reflection, and `reloadAllPrograms()` lifecycle (`Core/Program/ProgramManager.cpp`); unified ray-query hit interface combining SDFs and hardware RT geometry (`Scene/Scene.h`, `Scene/SceneRayQueryInterface.slang`, `Scene/SDFs/SDFGrid.h`); explicit high-precision accumulation (`RenderPasses/AccumulatePass/AccumulatePass.cpp`).
- **Left & why:** Dynamic DLL pass plugins (`FALCOR_PLUGIN_BASE_CLASS`) and stringly-typed `addEdge("PassA.out", "PassB.in")` (compile-time typed Rust handles catch wiring bugs immediately); C++/pybind11 sprawl; proprietary NVIDIA SDK passes.

### 4. blender/cycles
- **Commit:** `7c48cb71e997a022595910549ab6c5a8bb6c0e8d`
- **Licence:** Apache-2.0 (`cycles/LICENSE`), with adapted third-party files under compatible permissive licences (`Apache-2.0`, `BSD-3-Clause`, `MIT`, `Zlib` per `cycles/src/doc/license/readme.txt` and `cycles/src/doc/license/SPDX-license-identifiers.txt`). **Commercial code reuse: YES** (note: standalone Cycles is Apache-2.0, unlike Blender's GPL main app).
- **Taken:** `Scene` → flat `DeviceScene` boundary (`src/scene/devicescene.h`); stateless `(pixel, sample_index, dimension, seed)` Owen-scrambled Sobol-Burley / blue-noise sampling (`src/kernel/sample/pattern.h`) and sample-subset offsets (`src/integrator/render_scheduler.h`); time-budgeted chunking (`render_scheduler.cpp`, `work_tile_scheduler.h`); `OutputDriver`/`DisplayDriver` split (`src/session/output_driver.h`, `display_driver.h`); adaptive sampling checkpoints so quiet dark areas stop early.
- **Left & why:** Multi-backend runtime (`cuda`, `optix`, `hip`, `oneapi`, `metal`, `cpu`); SVM/OSL node-graph shader interpreters (`src/kernel/svm`, `osl`): films write Slang shaders directly.

### 5. mmp/pbrt-v4
- **Commit:** `b606ad9939ba076952c99e3a1a3e0a5d10f37fd9`
- **Licence:** Apache-2.0 (`pbrt-v4/LICENSE.txt`). **Commercial code reuse: YES**.
- **Taken:** Stateless `StartPixelSample(p, sampleIndex, dim)` contract (`src/pbrt/samplers.h`) and sample-range reproduction (`--debugstart` in `wavefront/integrator.cpp`); bounded spatial strip/tile capping (`scanlinesPerPass`, `maxQueueSize`) to cap VRAM and submission time; first-class time-interval `AnimatedTransform` on scene/camera entities (`src/pbrt/scene.h`).
- **Left & why:** CUDA/OptiX-only GPU compilation (`src/pbrt/gpu/`) and custom `.soa` code generator (`workitems.soa`); spectral/BSSRDF/MLT research integrators.

### 6. gfx-rs/wgpu
- **Commit:** `a0c9d51b7b2e08407b077462542eecdcc1e4a934`
- **Licence:** MIT OR Apache-2.0 (`wgpu/LICENSE.MIT`, `wgpu/LICENSE.APACHE`). **Commercial code reuse: YES**.
- **Taken:** Pure-data types crate (`wgpu-types`) and `noop`/mock backend pattern (`wgpu-hal/src/noop`) for headless CPU testing.
- **Left & why:** `wgpu` itself was rejected by `docs/measurements.md` section 1 (no GPU-written TLAS instances, no refit, no queue priority, no Slang→WGSL ray queries).

### 7. bevyengine/bevy (`crates/bevy_render`)
- **Commit:** `d2fc31555b83946e641488450dc06eb7e3c47538` (sparse checkout of `bevy/crates/bevy_render` + root files)
- **Licence:** MIT OR Apache-2.0 (`bevy/LICENSE-MIT`, `bevy/LICENSE-APACHE`). **Commercial code reuse: YES**.
- **Taken:** Immutable extract/snapshot boundary from CPU scene to GPU renderer (`bevy_render/src/lib.rs`) and `LayoutCache` deduplication (`render_resource/pipeline_cache.rs`).
- **Left & why:** ECS-coupled rendering (`bevy_ecs` schedules, `ExtractComponentPlugin`), game-frame pipelining, and frame pacing (wrong fit for offline films).

### 8. BVE-Reborn/rend3 (archived)
- **Commit:** `d088a841b0469d07d5a7ff3f4d784e97b4a194d5`
- **Licence:** Triple-licensed MIT OR Apache-2.0 OR Zlib (`rend3/LICENSE.MIT`, `rend3/LICENSE.APACHE`, `rend3/LICENSE.ZLIB`). **Commercial code reuse: YES**.
- **Taken:** Keeping windowing strictly outside the core renderer (`rend3/src/lib.rs`, `rend3-framework`) and dead-pass pruning in the render graph (`rend3/src/graph/mod.rs`).
- **Left & why:** Raster-only PBR forward routine (`rend3-routine`) and archived wgpu-0.1x codebase without hardware RT or offline accumulation.

### 9. linebender/vello
- **Commit:** `b14c41d4efb5aa1127c8509366185559cbd08720`
- **Licence:** MIT OR Apache-2.0 (`vello/LICENSE-MIT`, `vello/LICENSE-APACHE`). **Commercial code reuse: YES**.
- **Taken:** Common-core + headless image-regression test layout (`vello_common`, `vello_tests`) and upfront shader validation (`vello_gpu_shaders/src/compile.rs`).
- **Left & why:** 2D vector sparse-strip pipeline and WebGL/GLSL ES 300 down-compilation.

### 10. ash-rs/ash
- **Commit:** `262b731dca440eba411f2abd70cbfc3c7edec0d2`
- **Licence:** MIT OR Apache-2.0 (`ash/LICENSE-MIT`, `ash/LICENSE-APACHE`). **Commercial code reuse: YES**.
- **Taken:** Direct dependency inside `rendom-gpu` for raw Vulkan 1.3+ (`VK_KHR_ray_query`, `VK_KHR_acceleration_structure`, `VK_EXT_global_priority`, `VkPipelineCache`, timestamps); keep swapchain/windowing isolated from headless batch builds.
- **Left & why:** Raw unsafe Vulkan handles never leak above `rendom-gpu`.

### 11. Traverse-Research/gpu-allocator
- **Commit:** `fc22df05140b15ed6d764beabd12a1b807011bc5`
- **Licence:** MIT OR Apache-2.0 (`gpu-allocator/LICENSE-MIT`, `gpu-allocator/LICENSE-APACHE`). **Commercial code reuse: YES**.
- **Taken:** Direct Vulkan sub-allocator inside `rendom-gpu` (`buffer_device_address` for BLAS/TLAS, named allocations for VRAM tracking).
- **Left & why:** D3D12/Metal backends and ImGui visualizer features.

### 12. Rust-GPU/rust-gpu (sparse clone)
- **Commit:** `d61f8dea6da90c68b5c88b64d943e78ddbdcd03f` (sparse checkout of `rust-gpu/crates` + root files)
- **Licence:** MIT OR Apache-2.0 (`rust-gpu/LICENSE-MIT`, `rust-gpu/LICENSE-APACHE`). **Commercial code reuse: YES**.
- **Taken:** Only `depfile`-style dependency tracking for shader hot reload (`spirv-builder/src/depfile.rs`, `watch.rs`).
- **Left & why:** Nightly rustc coupling, slow compile times, and high friction for per-film shaders.

### 13. shader-slang/slang
- **Commit:** `1b2fae8b08db25bf11f6c51d3d51a0ba1612a40c`
- **Licence:** Read by hand from `slang/LICENSE`: **`Apache-2.0 WITH LLVM-exception`** (allows embedding compiled shader/runtime output into commercial binaries without Apache-2.0 Section 4(a)/(b)/(d) notice burdens on object code; third-party component notices under `slang/LICENSES` are all permissive: Apache-2.0, MIT, BSL-1.0, Unlicense, UOI-NCSA, CC-BY-4.0 for docs). **Commercial code reuse: YES**.
- **Taken:** Primary shader compiler (`rendom-shader`): module search paths, reflection, and exact `SourceLoc` file:line:column diagnostics across includes/imports (`include/slang.h`, `source/compiler-core/slang-source-loc.h`, `source/slang/slang-diagnostics.h`); confirmed by `docs/measurements.md` section 5.
- **Left & why:** Optional `slang-gfx` HAL (`include/slang-gfx.h`) and record-replay layer.

### 14. mitsuba-renderer/mitsuba3
- **Commit:** `a000d03bd0a5c2efb0faf085b784ffc5cc488b98`
- **Licence:** Read by hand from `mitsuba3/LICENSE`: **BSD 3-Clause PLUS an inbound-enhancement clause** (lines 28–36: you have zero obligation to share modifications, so private/commercial use is unrestricted; however, if you publicly release or send enhancements to the author without a separate agreement, you grant a perpetual royalty-free licence including sublicensing). **Commercial code reuse: YES**.
- **Taken:** Explicit `(seed, spp, profile)` arguments on render entry points (`include/mitsuba/render/integrator.h`, `sampler.h`) — never hidden global RNG — and clean `Film`/`AOV` separation (`src/integrators/aov.cpp`, `src/films/hdrfilm.cpp`).
- **Left & why:** Dr.Jit differentiable-rendering tape (`render_forward`/`render_backward`) and combinatorial C++ template builds.

### 15. Our earlier Python/OpenGL engine
- **Sources (read-only, not git):** `cli/engine.py`, `cli/drop.py`, `cli/CLI_DESIGN.md`, `engine_scene/README.md`, `engine_scene/glass_engine.py`, `worlds/gentle.py`.
- **Licence:** Internal owner-authored code. **Commercial code reuse: YES** (design/contracts; source directories are strictly read-only).
- **Taken:** `drop.py` / `CLI_DESIGN.md` agent CLI contract (uniform `{ok, command, data, next}` / error envelope, distinct exit codes, atomic temp+rename saves, `.history/`, `--dry-run`, `--base-rev`/`--expect-rev`, `doctor` checks); `gentle.py`'s closed-loop adaptive slice budgeting, `BELOW_NORMAL_PRIORITY_CLASS`, and single-card lock with stale-PID recovery.
- **Left & why:** In-memory string-patching of shader literals (`_sub()` in `engine.py`), `#line`-less GLSL concatenation, per-frame CPU mesh rebuilds, subclassing a hardcoded film renderer (`GlassEngine(SceneEngine)`), and relying on driver-only shader caches (~7 s cold starts).

## Part 2: Architectural Decisions Derived

1. **One-way crate borders (`Scene` → `Renderer` → `GPU`):** Scene + timeline stay pure CPU (`rendom-scene` + `rendom-motion` CPU path), raw Vulkan + BLAS/TLAS + allocator + timestamps stay inside `rendom-gpu`, render graph + barriers + dead-pass pruning + `Persistent`/`Optional` resources live in `rendom-graph`, and passes live in `rendom-look`/`rendom-render`. Preview and final run the same passes. (See `docs/ARCHITECTURE.md` for the live crate map.)
2. **Shaders:** Film shaders import engine modules (`#include`/`import`) with exact Slang `SourceLoc` diagnostics, transitive dependency tracking for hot reload (keeping the last valid pipeline alive on error), and content-addressed on-disk SPIR-V + `VkPipelineCache` caches.
3. **Deterministic sampling:** Stateless `(pixel, frame, sample, dimension, seed)` Sobol-Burley / blue-noise indexing, composable `(sample_offset, sample_count)` subsets, early dimensions spent on pixel jitter / shutter time / lens, and linear `RGBA32F` accumulation in fixed sample order (see `docs/measurements.md` section 8).
4. **Desktop gentle mode:** Bounded work slices targeting ~16 ms with closed-loop learned tile/slice costs, low priority, no forced pauses (confirmed in `docs/measurements.md` section 7), and a single-card process lock with stale-PID recovery.

## Part 3: How language models compose 3D scenes

Read on 24 December 2026 for `docs/AGENT_WORKFLOW.md`; the first eight rows were verified twice against the arXiv HTML text. No code was taken. OOB = out-of-bound rate (LayoutGPT definition); PSA = score for physically valid and fitting the request (0–100).

| Source | Tested on | Result |
|---|---|---|
| LayoutGPT, [arXiv 2305.15393](https://arxiv.org/html/2305.15393), Table 5 | GPT-4 writes numerical boxes directly, 3D-FRONT (423 bedrooms, 53 living rooms) | OOB 51 % bedrooms, 64 % living rooms |
| Holodeck, [arXiv 2312.09067](https://arxiv.org/html/2312.09067), Sec. 4.3, Table 1 | Human ranking of 4 layouts across 4 room types (rater count unreported) | MRR: relations+solver 0.706, at wall 0.645, random no-collision 0.369, raw coordinates 0.364 |
| I-Design, [arXiv 2404.02838](https://arxiv.org/html/2404.02838), Table 3, Sec. 5 | Scene graph + backtracking solver vs LayoutGPT, 20 bedrooms + 20 living rooms, human votes | Preferred 0.58 and 0.62; solver sometimes finds no place |
| LayoutVLM, [arXiv 2412.02193](https://arxiv.org/html/2412.02193), Tables 2 & 5 | 11 room types × 3 rooms, ≤80 objects; starting numbers + relations + optimiser | PSA 58.8 vs 18.0 (I-Design), 16.6 (LayoutGPT), 5.6 (Holodeck); no relations 6.7, no starting numbers 41.0, no visual grid marks 46.0 |
| Holodeck 2.0, [arXiv 2508.05899](https://arxiv.org/html/2508.05899), Sec. 3.3, 4.2 | Relations + solver + conflict feedback, indoor & open scenes, human choice | 75 % / 76 % prefer solver; without it PSA drops 82.7→45.3 indoors, 86.0→36.5 outdoors |
| SceneCraft, [arXiv 2403.01248](https://arxiv.org/html/2403.01248), Table 1 | Relation graph → Blender code → look-and-correct, 20 evaluated orders | Constraint score 88.9 vs 5.6 plain code; ablations: no skill library 64.5, no look-and-correct 26.1, no relation graph 3.2 |
| BlenderGym, [arXiv 2504.01786](https://arxiv.org/html/2504.01786), Table 1 & Sec. 4.3 | 245 start/goal pairs, models edit Blender code | Chamfer error: GPT-4o 11.22, Claude 3.5 Sonnet 11.29, humans 1.53; pairwise image comparisons improved selection |
| VSI-Bench, [arXiv 2412.14171](https://arxiv.org/html/2412.14171), Sec. 4.2, 5.2 | >5,000 spatial/size questions from video | Humans 79 %, best model ~33 points lower; step-by-step prompting lowered size accuracy by 8–21 % |
| 3D-GPT, [arXiv 2310.12945](https://arxiv.org/html/2310.12945); BlenderAlchemy, [arXiv 2404.17672](https://arxiv.org/html/2404.17672) | Parameterized generators; iterative pairwise material refinement | Parameters stay within generator bounds; pairwise selection with rollback (not tested against single-image judging) |
| Toric space, Lino & Christie 2015, DOI 10.1145/2766965 (HAL abstract only; PDF unopened) | Multi-target screen-space camera framing | Claims compact form for size, screen place, angle, visibility; math unchecked, not used |

**Limits:** None of these studies tested a film camera, screen-space wishes, mixed model/real scales in one frame, or repeated edits to the same scene.
**Taken:** Few explicit relations with metres and an escape to coordinates; deterministic non-searching solver that reports conflicts; numeric checks before pictures; measures/grids drawn on sheets; pairwise comparison.
**Left:** Time-limited search, neural/gradient optimisers, solving individual stones, treating a picture as proof of place/size/contact.

## Where the samples of a frame go

`crates/rendom-look/slang/plan.slang` allocates tile samples in proportion to each tile's noise. Optimal allocation for minimum total error at a fixed sample budget is J. Neyman, "On the Two Different Aspects of the Representative Method", *Journal of the Royal Statistical Society* 97 (1934). The GPU layout (always-full rounds, neighbouring samples sent to different rounds) is our own; no code was taken.
