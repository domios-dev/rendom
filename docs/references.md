# Reference Study: Engine Architecture and Crate Borders

This study examines 14 open-source graphics/rendering projects (cloned shallowly under `C:/Developer/art-engine-refs/`, never inside this repository) plus our existing Python/OpenGL engine (`dunebike` / `SIX`, read-only). Its goal is to give the contracts author a checked, source-verified basis for drawing `art-engine`'s crate borders for **offline art films** on a single Windows 11 RTX 4090 (24 GB): raymarched distance fields + thousands of moving solid pieces, deterministic out-of-order rendering, preview/final parity, hot-reloaded per-film shaders, gentle desktop mode, and an AI-agent-first CLI.

All paths below for the 14 cloned projects are relative to `C:/Developer/art-engine-refs/` and were verified directly on disk.

---

## Summary Table

| # | Project | Commit (`HEAD`) | Licence (from repo file) | Commercial code reuse | Depth |
|---|---|---|---|---|---|
| 1 | `EmbarkStudios/kajiya` (archived) | `9fdec0f074f9f822d395f9cfd041b58749e32303` | MIT OR Apache-2.0 (`kajiya/LICENSE-MIT`, `kajiya/LICENSE-APACHE`) | **YES** (excluding `ngx_dlss`) | Deep |
| 2 | `kvark/blade` | `1c7ed041cb24b707ed84fb986df366e36425989c` | MIT (`blade/LICENSE`) | **YES** | Deep |
| 3 | `NVIDIAGameWorks/Falcor` | `759aad033ff610fb0d82c74f7e0a508d0096d5f2` | BSD 3-Clause (`Falcor/LICENSE.md`); excludes linked NVIDIA SDKs | **YES** (core Falcor only; **NO** for linked DLSS/RTXGI/RTXDI/NRD) | Deep |
| 4 | `blender/cycles` | `7c48cb71e997a022595910549ab6c5a8bb6c0e8d` | Apache-2.0 default + compatible BSD-3/MIT/Zlib files (`cycles/LICENSE`, `cycles/src/doc/license/SPDX-license-identifiers.txt`) | **YES** | Deep |
| 5 | `mmp/pbrt-v4` | `b606ad9939ba076952c99e3a1a3e0a5d10f37fd9` | Apache-2.0 (`pbrt-v4/LICENSE.txt`) | **YES** | Deep |
| 6 | `gfx-rs/wgpu` | `a0c9d51b7b2e08407b077462542eecdcc1e4a934` | MIT OR Apache-2.0 (`wgpu/LICENSE.MIT`, `wgpu/LICENSE.APACHE`) | **YES** | Short |
| 7 | `bevyengine/bevy` (`crates/bevy_render`) | `d2fc31555b83946e641488450dc06eb7e3c47538` | MIT OR Apache-2.0 (`bevy/LICENSE-MIT`, `bevy/LICENSE-APACHE`) | **YES** | Short |
| 8 | `BVE-Reborn/rend3` (archived) | `d088a841b0469d07d5a7ff3f4d784e97b4a194d5` | MIT OR Apache-2.0 OR Zlib (`rend3/LICENSE.MIT`, `rend3/LICENSE.APACHE`, `rend3/LICENSE.ZLIB`) | **YES** | Short |
| 9 | `linebender/vello` | `b14c41d4efb5aa1127c8509366185559cbd08720` | MIT OR Apache-2.0 (`vello/LICENSE-MIT`, `vello/LICENSE-APACHE`) | **YES** | Short |
| 10 | `ash-rs/ash` | `262b731dca440eba411f2abd70cbfc3c7edec0d2` | MIT OR Apache-2.0 (`ash/LICENSE-MIT`, `ash/LICENSE-APACHE`) | **YES** | Short |
| 11 | `Traverse-Research/gpu-allocator` | `fc22df05140b15ed6d764beabd12a1b807011bc5` | MIT OR Apache-2.0 (`gpu-allocator/LICENSE-MIT`, `gpu-allocator/LICENSE-APACHE`) | **YES** | Short |
| 12 | `Rust-GPU/rust-gpu` (sparse) | `d61f8dea6da90c68b5c88b64d943e78ddbdcd03f` | MIT OR Apache-2.0 (`rust-gpu/LICENSE-MIT`, `rust-gpu/LICENSE-APACHE`) | **YES** | Short |
| 13 | `shader-slang/slang` | `1b2fae8b08db25bf11f6c51d3d51a0ba1612a40c` | Apache-2.0 WITH LLVM-exception (`slang/LICENSE`; third-party notices in `slang/LICENSES`) | **YES** | Short |
| 14 | `mitsuba-renderer/mitsuba3` | `a000d03bd0a5c2efb0faf085b784ffc5cc488b98` | BSD 3-Clause + inbound enhancement grant (`mitsuba3/LICENSE`) | **YES** (note: published enhancements grant upstream a perpetual licence) | Short |
| 15 | Old engine (`dunebike` / `SIX`) | Read-only snapshots (not git repos) | Internal / owner-owned | **YES** (ideas/contracts; sources are read-only) | Deep |

---

## Part 1: Deep-Dive Reference Projects

### 1. EmbarkStudios/kajiya (archived)
- **Commit:** `9fdec0f074f9f822d395f9cfd041b58749e32303`
- **Licence:** Dual-licensed MIT OR Apache-2.0 (`kajiya/LICENSE-MIT`, `kajiya/LICENSE-APACHE`). **Commercial code reuse: YES** (do not take `kajiya/crates/lib/ngx_dlss`, which wraps proprietary NVIDIA DLSS).
- **How it divides its code:**
  Workspace defined in `kajiya/Cargo.toml` splits libraries cleanly by abstraction level:
  - **Low-level Vulkan + shader/pipeline compilation (`kajiya-backend`):** `kajiya/crates/lib/kajiya-backend/src/vulkan/device.rs`, `kajiya/crates/lib/kajiya-backend/src/vulkan/ray_tracing.rs` (BLAS/TLAS & RT pipelines live directly in the Vulkan backend), `kajiya/crates/lib/kajiya-backend/src/vulkan/profiler.rs` (`gpu_profiler` timestamp queries), `kajiya/crates/lib/kajiya-backend/src/shader_compiler.rs` (HLSL via `shader_prepper` + `hassle_rs`/DXC), and `kajiya/crates/lib/kajiya-backend/src/pipeline_cache.rs` (lazy compilation + `is_stale()` hot-reload invalidation).
  - **Render graph (`kajiya-rg`):** `kajiya/crates/lib/kajiya-rg/src/graph.rs` (`RenderGraph`, resource creation/import/export, barrier planning via `vk_sync`), `kajiya/crates/lib/kajiya-rg/src/pass_builder.rs` (`PassBuilder::read`/`write`/`raster`), `kajiya/crates/lib/kajiya-rg/src/hl.rs` (`SimpleRenderPass` high-level pass builder + dynamic constant blobs), and `kajiya/crates/lib/kajiya-rg/src/temporal.rs` (`TemporalRenderGraph` for persistent cross-frame buffers).
  - **High-level renderer (`kajiya`):** ALL rendering techniques live inside ONE crate: `kajiya/crates/lib/kajiya/src/world_renderer.rs` (owns GPU meshes, instances, bindless set, BLAS/TLAS, and all sub-renderers), `kajiya/crates/lib/kajiya/src/world_render_passes.rs` (wires the per-frame graph), and per-technique modules under `kajiya/crates/lib/kajiya/src/renderers/` (`deferred.rs`, `lighting.rs`, `motion_blur.rs`, `dof.rs`, `post.rs`, `reference.rs`).
  - **Shared host/shader structs (`rust-shaders-shared`):** `kajiya/crates/lib/rust-shaders-shared/src/frame_constants.rs` and `kajiya/crates/lib/rust-shaders-shared/src/camera.rs`.
  - **Assets & viewer separated:** `kajiya/crates/lib/kajiya-asset/src/lib.rs`, `kajiya/crates/lib/kajiya-simple/src/main_loop.rs`, and binaries `kajiya/crates/bin/view` / `kajiya/crates/bin/bake`.
- **What it does well for our case:**
  - Proves a small Rust Vulkan + ray-tracing engine needs only **3 core GPU/render crates** (`backend` → `rg` → `renderer`), with BLAS/TLAS inside the backend and all render passes as modules inside one renderer crate.
  - `SimpleRenderPass` (`kajiya/crates/lib/kajiya-rg/src/hl.rs`) + `reference_path_trace` (`kajiya/crates/lib/kajiya/src/renderers/reference.rs`) shows how a complete ray-tracing pass can be declared in ~15 lines of Rust.
  - Per-pass GPU timestamps (`kajiya/crates/lib/kajiya-backend/src/vulkan/profiler.rs`) and `TemporalRenderGraph` (`kajiya/crates/lib/kajiya/src/world_render_passes.rs`) fit our profiling and multi-sample accumulation needs.
- **What we take:**
  - The 3-tier split (`gpu` → `graph` → `render`), keeping BLAS/TLAS inside `gpu` and all pass implementations as modules inside `render`.
  - Builder-based per-frame render graph with `Temporal` (persistent) handles, `SimpleRenderPass`-style binding sugar, and automatic barrier insertion.
  - Stale-entry pipeline cache invalidation (`kajiya/crates/lib/kajiya-backend/src/pipeline_cache.rs`).
- **What we leave and why:**
  - Real-time GI/denoising machinery (`rtdgi.rs`, `ircache.rs`, `taa.rs`, `rtr.rs` under `kajiya/crates/lib/kajiya/src/renderers/`): built for a 16 ms game budget; causes temporal smearing/flicker unacceptable for offline films.
  - `shader_compiler.rs`'s flat concatenation of `shader_prepper::SourceChunk` without `#line` directives (`kajiya/crates/lib/kajiya-backend/src/shader_compiler.rs`), which degrades include file:line error reporting.
  - `turbosloth` async lazy-eval runtime and archived Rust-GPU shader split (`rust-shaders`), which add build fragility without helping custom per-film shaders.

---

### 2. kvark/blade
- **Commit:** `1c7ed041cb24b707ed84fb986df366e36425989c`
- **Licence:** MIT (`blade/LICENSE`). **Commercial code reuse: YES**.
- **How it divides its code:**
  Workspace defined in `blade/Cargo.toml`:
  - **Low-level GPU HAL (`blade-graphics`):** `blade/blade-graphics/src/traits.rs` defines minimal traits (`ResourceDevice`, `ShaderDevice`, `CommandDevice`, `CommandEncoder`, `TransferEncoder`, `AccelerationStructureEncoder`, `PipelineEncoder`). Vulkan backend in `blade/blade-graphics/src/vulkan/command.rs` implements GPU crash breadcrumbs (`CrashHandler`), calibrated 64-bit GPU timestamp queries (`TimingState::resolve`), and descriptor update templates (`PipelineContext`).
  - **Shader data derive macro (`blade-macros`):** `blade/blade-macros/src/shader_data.rs` generates `ShaderData` layouts and binding code from plain Rust structs so bind-group boilerplate disappears.
  - **Asset & dependency-tracked cooking (`blade-asset`):** `blade/blade-asset/src/lib.rs` tracks transitive source dependencies (`Cooker::add_dependency`) and versions handles for hot reload.
  - **Ray-traced renderer (`blade-render`):** `blade/blade-render/src/render/mod.rs` owns both `RenderMode::RealTime` (ReSTIR + denoiser) and a ground-truth canonical path-tracing mode with `max_accumulated_samples`, plus `DebugMode` AOV inspection. `blade/blade-render/src/shader.rs` preprocesses WGSL `#include` and `#use` (injecting Rust enums/bitflags/sizes as WGSL `const`s).
  - **Optional engine/UI layers:** `blade/blade-engine/src/lib.rs`, `blade/blade-egui/src/lib.rs`, `blade/blade-helpers/src/camera.rs`.
- **What it does well for our case:**
  - `blade-graphics` is the cleanest modern Rust model for a **sharp, no-bloat GPU crate**: BLAS build/refit + TLAS build (`AccelerationStructureEncoder`), GPU pass timing (`last_timing()`), and GPU crash-marker breadcrumbs (`CrashHandler` in `blade/blade-graphics/src/vulkan/command.rs`) are first-class citizens—essential when debugging 2 s WDDM TDR timeouts on Windows 11.
  - `#[derive(ShaderData)]` (`blade/blade-macros/src/shader_data.rs`) eliminates manual descriptor layout/binding drift.
  - Injecting Rust enums/flags into shaders (`#use` in `blade/blade-render/src/shader.rs`) keeps host/shader constants synchronized.
- **What we take:**
  - Sharp trait/struct surface for `art-gpu` with BLAS/TLAS refit+build, calibrated per-pass GPU timestamps, and GPU crash breadcrumbs.
  - Struct-driven shader resource binding (`ShaderData` pattern) and transitive `#include` dependency tracking (`blade-asset` style) for hot reload.
- **What we leave and why:**
  - WGSL text concatenation with `_failure.wgsl` dump (`blade/blade-render/src/shader.rs`, `FAILURE_DUMP_NAME`): WGSL lacks `#line`, so errors point into a temporary concatenated dump rather than the user's source file/line.
  - Multi-backend portability tax (`blade/blade-graphics/src/gles`, `blade/blade-graphics/src/metal`, WebAssembly/Android/XR crates in `blade/Cargo.toml`): we target Windows 11 + RTX 4090 first.
  - ReSTIR/real-time GI approximations in `blade/blade-render/src/render/mod.rs`.

---

### 3. NVIDIAGameWorks/Falcor
- **Commit:** `759aad033ff610fb0d82c74f7e0a508d0096d5f2`
- **Licence:** BSD 3-Clause (`Falcor/LICENSE.md`), **explicitly excluding** linked third-party NVIDIA SDKs listed at the bottom of `Falcor/LICENSE.md`: DLSS, RTXGI, RTXDI, and NRD. **Commercial code reuse: YES for core Falcor (BSD-3-Clause); NO for DLSS/RTXGI/RTXDI/NRD passes without accepting NVIDIA's separate SDK licences.**
- **How it divides its code:**
  - **Core API + Slang shader system (`Falcor/Source/Falcor/Core`):** `Falcor/Source/Falcor/Core/API/Device.h`, `Falcor/Source/Falcor/Core/API/ComputeContext.h`, `Falcor/Source/Falcor/Core/API/CopyContext.h`, plus `Falcor/Source/Falcor/Core/Program/ProgramManager.h` and `Falcor/Source/Falcor/Core/Program/ProgramManager.cpp` (drives Slang directly via `spCompile`, `spGetDiagnosticOutput`, entry-point specialization, Slang reflection, and `reloadAllPrograms()`).
  - **Declarative RenderGraph (`Falcor/Source/Falcor/RenderGraph`):** `Falcor/Source/Falcor/RenderGraph/RenderGraph.h` (DAG of named passes with data and execution edges), `Falcor/Source/Falcor/RenderGraph/RenderPass.h` (`reflect()` / `compile()` / `execute()` + `RenderData`), `Falcor/Source/Falcor/RenderGraph/RenderPassReflection.h` (`Input`/`Output`/`Internal` fields with `Flags::Optional` and `Flags::Persistent`), and `Falcor/Source/Falcor/RenderGraph/ResourceCache.h`.
  - **Unified Hybrid Scene (`Falcor/Source/Falcor/Scene`):** `Falcor/Source/Falcor/Scene/Scene.h` manages static/dynamic/instanced triangle BLASes **alongside procedural/SDF BLASes** (`Falcor/Source/Falcor/Scene/SDFs/SDFGrid.h`) in one TLAS with unified `HitInfo` (`Falcor/Source/Falcor/Scene/HitInfo.slang`) and a clean `ISceneRayQuery` interface (`Falcor/Source/Falcor/Scene/SceneRayQueryInterface.slang`).
  - **Host/device shared types (`Falcor/Source/Falcor/Utils`):** `Falcor/Source/Falcor/Utils/HostDeviceShared.slangh` lets one header define aligned structs/enums for both host and Slang.
  - **Modular RenderPasses (`Falcor/Source/RenderPasses`):** e.g., `Falcor/Source/RenderPasses/AccumulatePass/AccumulatePass.cpp` (high-precision accumulation with `PrecisionMode`, `maxFrameCount`, `autoReset` on scene/camera change, Python bindings).
- **What it does well for our case:**
  - **Best reference for hybrid SDF + solid-piece scenes:** Falcor proves that triangle meshes (instanced stones) and SDF geometry can coexist under one TLAS/ray-query interface (`Scene.h`, `SceneRayQueryInterface.slang`, `SDFGrid.h`), sharing lights, shadows, and shading.
  - **Best reference for Slang compilation, reflection, and hot reload:** `ProgramManager.cpp` keeps Slang diagnostics with true file/line mapping, reflects bindings directly from Slang layouts, and reloads all registered programs cleanly.
  - **`RenderPassReflection` flags (`Optional` / `Persistent`):** lets optional AOVs (depth, normals, motion, masks) cost zero memory/compute unless requested by the output configuration.
- **What we take:**
  - `Optional` and `Persistent` resource flags on render-graph pass outputs.
  - Slang-native compilation + reflection + `reloadAllPrograms()` lifecycle (if the shader probe picks Slang).
  - Unified ray-query hit abstraction combining analytical/grid SDF hits with hardware RT triangle hits in one lighting/fog integrator.
  - `AccumulatePass` discipline: explicit precision modes (`RGBA32F` / compensated sum) and deterministic reset triggers.
- **What we leave and why:**
  - Dynamic DLL plugin loading for every render pass (`FALCOR_PLUGIN_BASE_CLASS` in `Falcor/Source/Falcor/RenderGraph/RenderPass.h`) and stringly-typed `RenderGraph::addEdge("PassA.out", "PassB.in")`: overkill for an internal Rust workspace where compile-time typed handles catch wiring mistakes immediately.
  - C++ inheritance/pybind11 sprawl across every pass and proprietary NVIDIA SDK passes (DLSS/NRD/RTXDI/RTXGI).

---

### 4. blender/cycles
- **Commit:** `7c48cb71e997a022595910549ab6c5a8bb6c0e8d`
- **Licence:** Apache-2.0 (`cycles/LICENSE`), with adapted third-party files under compatible permissive licences (`Apache-2.0`, `BSD-3-Clause`, `MIT`, `Zlib` per `cycles/src/doc/license/readme.txt` and `cycles/src/doc/license/SPDX-license-identifiers.txt`). **Commercial code reuse: YES** (note: standalone Cycles is Apache-2.0, unlike Blender's GPL main app).
- **How it divides its code:**
  - **Scene vs DeviceScene (`cycles/src/scene`):** High-level editable scene graph (`cycles/src/scene/camera.h`, `cycles/src/scene/attribute.h`, `cycles/src/scene/background.h`) is compiled into flat device arrays in `cycles/src/scene/devicescene.h` (`DeviceScene`: BVH nodes, triangle verts, `object_motion`, `camera_motion`, lights, volume octrees, shaders).
  - **Session, Tiles, Buffers & I/O drivers (`cycles/src/session`):** `cycles/src/session/session.h` owns the render control loop, `cycles/src/session/tile.h` (`TileManager`) splits large frames and writes partial tile EXRs to disk (`temp_dir`), `cycles/src/session/buffers.h` manages multi-pass AOV buffers, and `cycles/src/session/output_driver.h` / `cycles/src/session/display_driver.h` decouple image export and live display from path tracing.
  - **Scheduler & GPU Wavefront Integrator (`cycles/src/integrator`):** `cycles/src/integrator/render_scheduler.h` and `cycles/src/integrator/render_scheduler.cpp` decide *how many samples* to run per chunk based on measured per-sample time, adaptive sampling checkpoints, and display update budgets—and support `use_sample_subset` (`sample_subset_offset`, `sample_subset_length`) for distributed/resumable rendering. `cycles/src/integrator/path_trace_work_gpu.h` and `cycles/src/integrator/work_tile_scheduler.h` dispatch bounded-state SoA work tiles to the GPU.
  - **Stateless Deterministic Sampling (`cycles/src/kernel/sample`):** `cycles/src/kernel/sample/pattern.h` implements Owen-scrambled Sobol-Burley and blue-noise Morton-curve sampling indexed purely by `(x, y, sample, dimension, seed)`.
  - **Device Abstraction (`cycles/src/device`):** `cycles/src/device/device.h`, `cycles/src/device/queue.h`, `cycles/src/device/memory.h`, with backends under `cycles/src/device/cuda`, `cycles/src/device/optix`, `cycles/src/device/metal`, `cycles/src/device/hip`, `cycles/src/device/oneapi`, `cycles/src/device/cpu`, and `cycles/src/device/dummy` (for testing).
- **What it does well for our case:**
  - **The single closest architectural match to offline art-film production.** Everything we care about—deterministic sample subsets, resumable tile output, preview-vs-final sharing one integrator (`resolution_divider` + `samples`), adaptive sampling so dark regions stop early, and clean separation of `Scene` / `DeviceScene` / `Session` / `RenderScheduler` / `OutputDriver`—is solved in battle-tested production code.
  - Its time-budgeted sample chunking (`cycles/src/integrator/render_scheduler.cpp`) and `WorkTileScheduler` (`cycles/src/integrator/work_tile_scheduler.h`) directly solve keeping a desktop responsive without throwing away GPU occupancy.
- **What we take:**
  - The `Scene` → `DeviceScene` compilation boundary, keeping CPU editing types completely separate from flat GPU buffers.
  - Stateless `(pixel, sample_index, dimension, seed)` Sobol-Burley / blue-noise sampling (`cycles/src/kernel/sample/pattern.h`) + `sample_subset_offset`/`length` for resumable and preview=final rendering.
  - `RenderScheduler` + `WorkTileScheduler` split (job scheduling & adaptive chunking separate from the renderer passes).
  - `OutputDriver` / `DisplayDriver` boundary so headless PNG/EXR writing and the future live window plug into the same renderer without polluting it.
  - Adaptive sampling variance checks on aligned sample checkpoints so quiet black areas stop sampling early.
- **What we leave and why:**
  - Multi-backend GPU runtime (`cuda`, `optix`, `hip`, `oneapi`, `metal`, `cpu` in `cycles/src/device/`) and SVM/OSL node-graph shader interpreters (`cycles/src/kernel/svm`, `cycles/src/kernel/osl`): our artists and AI workers write real GPU shaders (Slang/GLSL) directly for one RTX 4090, not Blender node graphs.

---

### 5. mmp/pbrt-v4
- **Commit:** `b606ad9939ba076952c99e3a1a3e0a5d10f37fd9`
- **Licence:** Apache-2.0 (`pbrt-v4/LICENSE.txt`). **Commercial code reuse: YES**.
- **How it divides its code:**
  - **Declarative Scene + Animated Transforms (`pbrt-v4/src/pbrt/scene.h`):** `SceneEntity`, `TransformedSceneEntity` (`AnimatedTransform`), `CameraSceneEntity`, `ShapeSceneEntity` carry exact source file locations (`FileLoc`) for validation diagnostics and represent motion blur natively as time-interpolated transforms.
  - **Deterministic Samplers (`pbrt-v4/src/pbrt/samplers.h`):** Unified `StartPixelSample(Point2i p, int sampleIndex, int dim)` interface across `HaltonSampler`, `SobolSampler`, `PMJ02BNSampler` (Owen-scrambled / blue-noise Cranley-Patterson rotation), and `IndependentSampler`, explicitly decoupled from execution order.
  - **Wavefront GPU Integrator (`pbrt-v4/src/pbrt/wavefront/`):** `pbrt-v4/src/pbrt/wavefront/integrator.h`, `pbrt-v4/src/pbrt/wavefront/integrator.cpp`, and `pbrt-v4/src/pbrt/wavefront/workitems.soa` (code-generated SoA queues: `PixelSampleState`, `RayWorkItem`, `ShadowRayWorkItem`, `MediumSampleWorkItem`). `WavefrontPathIntegrator::Render()` partitions the image into bounded `scanlinesPerPass` strips (capped at `maxSamples = 1024 * 1024` rays per pass in `pbrt-v4/src/pbrt/wavefront/integrator.cpp`) and loops over `sampleIndex` with `--debugstart` range support for reproducing any exact sample.
  - **Backend split (`pbrt-v4/src/pbrt/cpu/` vs `pbrt-v4/src/pbrt/gpu/`):** `WavefrontAggregate` (`pbrt-v4/src/pbrt/wavefront/integrator.h`) swaps between `CPUAggregate` and `OptiXAggregate` (`pbrt-v4/src/pbrt/gpu/optix`).
- **What it does well for our case:**
  - Cleanest formulation of **stateless sample indexing** (`StartPixelSample(p, sampleIndex, dim)`) and **`--debugstart first,count`** reproducibility—vital when an AI worker needs to reproduce and debug a single broken frame or firefly sample.
  - Scanline-band work capping (`scanlinesPerPass`, `maxQueueSize` in `pbrt-v4/src/pbrt/wavefront/integrator.cpp`) bounds both VRAM usage and per-submission GPU duration naturally.
  - `AnimatedTransform` directly on scene entities (`pbrt-v4/src/pbrt/scene.h`) makes per-sample shutter motion blur a core scene primitive rather than a post-process hack.
- **What we take:**
  - `StartPixelSample(pixel, sample_index, dim)` contract and sample-range debugging CLI flags (`--sample-range first,count`).
  - Bounded spatial strip / tile work capping so peak VRAM and GPU slice time stay predictable regardless of 1080x1920 vs 4K resolution.
  - First-class time-interval transforms on scene/camera entities for true switchable motion blur.
- **What we leave and why:**
  - CUDA/OptiX-only GPU compilation (`PBRT_CPU_GPU` macros and `pbrt-v4/src/pbrt/gpu/`) and custom `.soa` code generator (`workitems.soa`): we are building a Rust + Vulkan/wgpu engine with hot-reloaded shaders, not a C++/CUDA megakernel/wavefront compiler.
  - Full spectral/BSSRDF/MLT research complexity (`MLTSampler`, `SubsurfaceScatterWorkItem`) unless a specific film demands it.

---

## Part 2: Short Reference Entries

### 6. gfx-rs/wgpu
- **Commit:** `a0c9d51b7b2e08407b077462542eecdcc1e4a934`
- **Licence:** MIT OR Apache-2.0 (`wgpu/LICENSE.MIT`, `wgpu/LICENSE.APACHE`). **Commercial code reuse: YES**.
- **How it divides its code:** Workspace in `wgpu/Cargo.toml` separates public API (`wgpu/wgpu/src/lib.rs`), shared descriptor types (`wgpu/wgpu-types`), validation/tracking/ray-tracing core (`wgpu/wgpu-core/src/lib.rs`, `wgpu/wgpu-core/src/ray_tracing.rs`, `wgpu/wgpu-core/src/ray_tracing_pipeline.rs`), unsafe platform HAL (`wgpu/wgpu-hal/src/vulkan`, `dx12`, `metal`, `gles`, `noop`), and shader IR/translator (`wgpu/naga/src/lib.rs`).
- **What it does well for our case:** Demonstrates clean separation between pure-data types (`wgpu/wgpu-types`), state tracking (`wgpu/wgpu-core`), and backend HAL (`wgpu/wgpu-hal` including a `wgpu/wgpu-hal/src/noop` backend for headless CPU testing), and already has experimental BLAS/TLAS support (`wgpu/wgpu-core/src/ray_tracing.rs`).
- **What we take:** The `noop`/mock backend pattern for unit-testing our render graph without a GPU, and `wgpu` itself as a candidate evaluated by the separate GPU probe task.
- **What we leave and why:** WebGPU browser sandboxing, multi-API translation tax, and `naga` WGSL restrictions (if our GPU probe chooses raw Vulkan + Slang).

### 7. bevyengine/bevy (`crates/bevy_render`)
- **Commit:** `d2fc31555b83946e641488450dc06eb7e3c47538` (sparse checkout of `bevy/crates/bevy_render` + root files)
- **Licence:** MIT OR Apache-2.0 (`bevy/LICENSE-MIT`, `bevy/LICENSE-APACHE`). **Commercial code reuse: YES**.
- **How it divides its code:** `bevy/crates/bevy_render/src/lib.rs` isolates rendering into a separate `SubApp` fed by `ExtractSchedule`, with `bevy/crates/bevy_render/src/renderer/mod.rs` (where `RenderGraph` is now a `bevy_ecs::Schedule` of `RenderGraphSystems::{Begin, Render, Submit, Finish}`), `bevy/crates/bevy_render/src/render_resource/pipeline_cache.rs` (async `PipelineCache` + `LayoutCache`), `bevy/crates/bevy_render/src/render_phase/`, `bevy/crates/bevy_render/src/diagnostic/tracy_gpu.rs`, and `bevy/crates/bevy_render/src/gpu_readback.rs`.
- **What it does well for our case:** Shows the value of a clean **extract/snapshot boundary** between scene state and GPU render state, plus async pipeline caching and `gpu_readback.rs`.
- **What we take:** Immutable snapshot extraction from CPU scene to GPU renderer, and `LayoutCache` deduplication.
- **What we leave and why:** ECS-coupled rendering (`bevy_ecs` schedules, `ExtractComponentPlugin`, `RenderEntity`), game-frame pipelining (`pipelined_rendering.rs`), and frame pacing (`framepace`): `docs/BRIEF.md` explicitly rejects "ECS for its own sake" and 16 ms game loops.

### 8. BVE-Reborn/rend3 (archived)
- **Commit:** `d088a841b0469d07d5a7ff3f4d784e97b4a194d5`
- **Licence:** Triple-licensed MIT OR Apache-2.0 OR Zlib (`rend3/LICENSE.MIT`, `rend3/LICENSE.APACHE`, `rend3/LICENSE.ZLIB`). **Commercial code reuse: YES**.
- **How it divides its code:** Workspace in `rend3/Cargo.toml`: vocabulary types (`rend3/rend3-types`), core renderer + resource managers + render graph (`rend3/rend3/src/lib.rs`, `rend3/rend3/src/graph/mod.rs`), reusable pass routines (`rend3/rend3-routine/src/lib.rs`: `pbr`, `skybox.rs`, `tonemapping.rs`), and strictly optional windowing (`rend3/rend3-framework`), glTF, and egui crates.
- **What it does well for our case:** `rend3/rend3/src/lib.rs` explicitly keeps window/event-loop handling out of the core renderer ("a small cog in a big machine"), and `rend3/rend3/src/graph/mod.rs` splits node declaration ("outside") from execution callbacks ("inside") while pruning unused passes and deduplicating compatible render passes.
- **What we take:** Keeping windowing/viewer strictly outside the core renderer, and dead-pass pruning in the render graph (so disabled AOVs or effects never execute).
- **What we leave and why:** Raster-only PBR forward routine (`rend3-routine`) and archived wgpu-0.1x codebase with no hardware ray tracing or offline accumulation.

### 9. linebender/vello
- **Commit:** `b14c41d4efb5aa1127c8509366185559cbd08720`
- **Licence:** MIT OR Apache-2.0 (`vello/LICENSE-MIT`, `vello/LICENSE-APACHE`). **Commercial code reuse: YES**.
- **How it divides its code:** Workspace in `vello/Cargo.toml` separates shared CPU geometry/encoding/tile primitives (`vello/vello_common/src/lib.rs`, `tile.rs`, `strip.rs`), pure-CPU reference renderer (`vello/vello_cpu/src/lib.rs`), GPU sparse-strip renderer (`vello/vello_gpu/src/lib.rs`), build-time shader validation/reflection/transpilation (`vello/vello_gpu_shaders/src/compile.rs`), and headless image-regression tests (`vello/vello_tests`).
- **What it does well for our case:** Clean **common-core + headless image-regression testing** layout (`vello/vello_common` + `vello/vello_tests`), and build-time shader linting/validation (`vello/vello_gpu_shaders/src/compile.rs`) that catches shader errors before a render starts.
- **What we take:** Dedicated image-regression test discipline and upfront shader lint/validation tooling in our shader crate/CLI.
- **What we leave and why:** 2D vector sparse-strip architecture and WebGL/GLSL ES 300 down-compilation (`vello/vello_gpu_shaders/src/compile.rs`): unrelated to 3D raymarching + ray tracing.

### 10. ash-rs/ash
- **Commit:** `262b731dca440eba411f2abd70cbfc3c7edec0d2`
- **Licence:** MIT OR Apache-2.0 (`ash/LICENSE-MIT`, `ash/LICENSE-APACHE`). **Commercial code reuse: YES**.
- **How it divides its code:** `ash/ash/src/lib.rs` is a single thin crate generated from `vk.xml` (`ash/ash/src/vk.rs`, `ash/ash/src/extensions_generated.rs`, `ash/ash/src/tables.rs`) plus hand-written ergonomic loaders (`ash/ash/src/entry.rs`, `ash/ash/src/instance.rs`, `ash/ash/src/device.rs`, `ash/ash/src/extensions`), with window-surface glue isolated in `ash/ash-window`.
- **What it does well for our case:** Zero-overhead access to every Vulkan 1.3 / RTX 4090 feature (`VK_KHR_ray_query`, `VK_KHR_acceleration_structure`, `VK_EXT_global_priority`, `VkPipelineCache`, calibrated timestamps) without waiting on an abstraction layer.
- **What we take:** Direct dependency inside `art-gpu` (if the GPU probe chooses raw Vulkan), and keeping `ash-window` / swapchain isolated to `art-view` or an optional feature so headless batch CLI builds need zero windowing.
- **What we leave and why:** Raw unsafe Vulkan handles must never leak above `art-gpu` into `art-render`, `art-scene`, or `art-cli`.

### 11. Traverse-Research/gpu-allocator
- **Commit:** `fc22df05140b15ed6d764beabd12a1b807011bc5`
- **Licence:** MIT OR Apache-2.0 (`gpu-allocator/LICENSE-MIT`, `gpu-allocator/LICENSE-APACHE`). **Commercial code reuse: YES**.
- **How it divides its code:** `gpu-allocator/src/lib.rs` separates backend-agnostic TLSF/dedicated sub-allocators (`gpu-allocator/src/allocator`) from thin backend bindings (`gpu-allocator/src/vulkan/mod.rs`, `d3d12`, `metal`) and an optional memory visualizer (`gpu-allocator/src/visualizer`).
- **What it does well for our case:** Pure-Rust, battle-tested Vulkan sub-allocator supporting `buffer_device_address` (required for BLAS/TLAS) and named allocations for leak/VRAM tracking on our 24 GB RTX 4090.
- **What we take:** Direct dependency inside `art-gpu` (if raw Vulkan is chosen); require every GPU allocation to carry a human-readable debug name so VRAM budgets are observable.
- **What we leave and why:** D3D12/Metal features and ImGui visualizer dependencies (disable unused Cargo features).

### 12. Rust-GPU/rust-gpu (sparse clone)
- **Commit:** `d61f8dea6da90c68b5c88b64d943e78ddbdcd03f` (sparse checkout of `rust-gpu/crates` + root files)
- **Licence:** MIT OR Apache-2.0 (`rust-gpu/LICENSE-MIT`, `rust-gpu/LICENSE-APACHE`). **Commercial code reuse: YES**.
- **How it divides its code:** `rust-gpu/Cargo.toml` splits the rustc SPIR-V codegen backend (`rust-gpu/crates/rustc_codegen_spirv/src/lib.rs`), GPU stdlib including RT intrinsics (`rust-gpu/crates/spirv-std/src/ray_tracing.rs`), build/watch orchestration (`rust-gpu/crates/spirv-builder/src/lib.rs`, `rust-gpu/crates/spirv-builder/src/watch.rs`), and CLI driver (`rust-gpu/crates/cargo-gpu/src/main.rs`).
- **What it does well for our case:** Demonstrates true host/device type sharing and dependency-file hot-reload watching (`rust-gpu/crates/spirv-builder/src/depfile.rs`, `rust-gpu/crates/spirv-builder/src/watch.rs`).
- **What we take:** Only the idea of `depfile`-style dependency tracking for shader hot reload.
- **What we leave and why:** Nightly rustc toolchain coupling, slow compile times, and high friction for AI workers writing custom per-film shaders in minutes (`docs/BRIEF.md`).

### 13. shader-slang/slang
- **Commit:** `1b2fae8b08db25bf11f6c51d3d51a0ba1612a40c`
- **Licence:** Read by hand from `slang/LICENSE`: **`Apache-2.0 WITH LLVM-exception`** (allows embedding compiled shader/runtime output into commercial binaries without Apache-2.0 Section 4(a)/(b)/(d) notice burdens on object code; third-party component notices under `slang/LICENSES` are all permissive: Apache-2.0, MIT, BSL-1.0, Unlicense, UOI-NCSA, CC-BY-4.0 for docs). **Commercial code reuse: YES**.
- **How it divides its code:** Public C/COM API in `slang/include/slang.h`; compiler driver and options in `slang/source/slang/slang-compiler.cpp` and `slang-compiler-api.cpp`; rich diagnostic and exact source-location tracking in `slang/source/slang/slang-diagnostics.h` and `slang/source/compiler-core/slang-source-loc.h` (`SourceFile`, `SourceView`, `SourceLoc` map every token/IR instruction back to original file, line, column, and macro/module origin); standalone CLI in `slang/source/slangc`.
- **What it does well for our case:** Native module `import` (replacing fragile `#include` string pasting), interfaces/generics for pluggable SDFs/materials, built-in SPIR-V reflection, and byte-accurate `SourceLoc` diagnostics across imported modules—directly solving our custom-film-shader and file:line-error requirements.
- **What we take:** Strongest architectural model for `art-shader` (module search paths, reflection API, rich file:line diagnostics); whether we invoke `slang` or `glslang`/`shaderc` is left to the separate shader probe.
- **What we leave and why:** Slang's optional GFX layer (`slang/include/slang-gfx.h`) and record-replay infrastructure (`slang/source/slang-record-replay`): we own our thin Rust GPU layer.

### 14. mitsuba-renderer/mitsuba3
- **Commit:** `a000d03bd0a5c2efb0faf085b784ffc5cc488b98`
- **Licence:** Read by hand from `mitsuba3/LICENSE`: **BSD 3-Clause PLUS an inbound-enhancement clause** (lines 28–36: you have zero obligation to share modifications, so private/commercial use is unrestricted; however, if you publicly release or send enhancements to the author without a separate agreement, you grant a perpetual royalty-free licence including sublicensing). **Commercial code reuse: YES**.
- **How it divides its code:** Core runtime & math (`mitsuba3/include/mitsuba/core`), rendering interfaces (`mitsuba3/include/mitsuba/render/integrator.h`, `mitsuba3/include/mitsuba/render/sampler.h`, `mitsuba3/src/render/scene.cpp`), backend-specific acceleration includes (`mitsuba3/src/render/scene_optix.inl`, `mitsuba3/src/render/scene_embree.inl`, `mitsuba3/src/render/scene_metal.inl`), and clean plugin directories (`mitsuba3/src/integrators`, `mitsuba3/src/samplers`, `mitsuba3/src/films`, `mitsuba3/src/shapes`, `mitsuba3/src/bsdfs`, `mitsuba3/src/media`, `mitsuba3/src/volumes`).
- **What it does well for our case:** Crystal-clear API contract on `Integrator::render(scene, sensor, seed, spp, develop, evaluate, profile)` (`mitsuba3/include/mitsuba/render/integrator.h`) and explicit wavefront sampler seeding `Sampler::seed(seed, wavefront_size)` (`mitsuba3/include/mitsuba/render/sampler.h`) with host/device profiling separated out of the box.
- **What we take:** Explicit `(seed, spp, profile)` arguments at the top-level render entry point (never hidden global RNG state), and clean `Film`/`AOV` separation (`mitsuba3/src/integrators/aov.cpp`, `mitsuba3/src/films/hdrfilm.cpp`).
- **What we leave and why:** Dr.Jit AD/differentiable rendering tape (`JitObject`, `render_forward`/`render_backward` in `integrator.h`) and C++ template-variant combinatorial builds: we render films, not inverse-rendering gradient optimizations.

---

### 15. Our Old Engine (`dunebike` / `SIX`, read-only)
- **Commit / Snapshot:** Not git repositories. Read-only sources at:
  - `C:/Developer/dunebike/work/banner/drop50/cli/engine.py` (465 lines)
  - `C:/Developer/dunebike/work/banner/drop50/cli/drop.py` (816 lines)
  - `C:/Developer/dunebike/work/banner/drop50/cli/CLI_DESIGN.md`
  - `B:/Archive/SIX-2026-12-24/kepler/engine_scene/README.md`
  - `B:/Archive/SIX-2026-12-24/kepler/engine_scene/glass_engine.py`
  - `B:/Archive/SIX-2026-12-24/kepler/worlds/gentle.py`
- **Licence:** Internal owner-authored code. **Commercial code reuse: YES** (design/contracts; source directories are strictly read-only).
- **How it divides its code:**
  - **Agent-first CLI & Revisioned Scene Store (`drop.py`, `CLI_DESIGN.md`):** `Store` keeps canonical scene JSON (`drop.scene/1`), atomic temp-file + `os.replace` saves, `.history/NNNNN.json` snapshots + `log.jsonl`, optimistic concurrency (`--expect-rev`), `--dry-run` diffs, idempotent ops, uniform JSON `{ok, command, data, next}` / `{ok, error:{code, message, hint}}` envelopes, distinct exit codes (2/3/4/5/6), and `drop doctor` byte/pixel parity checks.
  - **Monolithic GL Adapter (`engine.py`):** `SceneEngine` owns one `moderngl` context, concatenates GLSL text and patches literal strings in memory (`shader_sources()`), rebuilds meshes every frame, renders 7 shadow cubes + 3-bounce SH GI bake + reflection/main/resolve/post passes, and enforces a 4 GB RSS cap (`check_rss`).
  - **Per-Film Subclass Override (`B:/Archive/SIX-2026-12-24/kepler/engine_scene/glass_engine.py`, `B:/Archive/SIX-2026-12-24/kepler/engine_scene/README.md`):** Because `SceneEngine` was hardcoded to THE DROP hall, SIX had to subclass `SceneEngine` (`GlassEngine`), bypass its entire renderer, and reuse only its GL context, `common.glsl`/`sdf_lib.glsl`, camera math, and `post.frag`.
  - **Desktop Gentle Mode (`B:/Archive/SIX-2026-12-24/kepler/worlds/gentle.py`):** Sets `BELOW_NORMAL_PRIORITY_CLASS` (`0x4000`), coordinates single-GPU access via `gpu.lock` with stale-PID/hang recovery, and uses adaptive 64×64 tile slicing (`class Tiles`) where each tile learns its fractional share of a `12 ms` target slice (`SLICE=.012`), merges adjacent row tiles into one scissor draw, calls `finish()`, and optionally sleeps `SLICE_PAUSE`.
- **What it does well for our case:**
  - **`CLI_DESIGN.md` / `drop.py` is already an ideal AI-agent CLI contract.**
  - **`gentle.py` proved in real RTX 4090 production that adaptive ~12 ms tile slices keep Windows 11 usable at only modest throughput cost** (comment on line 3: `12 ms without pause = 0.61 s/frame, worst slice 9 ms, same pixels`).
  - **`glass_engine.py` shows what a new film actually needs from the engine:** context/device, shared SDF/noise/post shaders, accumulation buffer, tile slicer, and camera/shutter math—NOT hardcoded hall geometry.
- **What we take:**
  - The entire `drop.py` CLI grammar, JSON envelope, revisioned atomic `Store`, `--dry-run`, `--expect-rev`, and `doctor` parity philosophy.
  - `gentle.py`'s closed-loop adaptive tile-budget slicer, low process priority, and single-card lock with dead-process/hang detection.
  - Per-region (`box`) sample boosting idea from `glass_engine.py` (or adaptive variance stopping) to avoid wasting samples on empty black pixels.
- **What we leave and why:**
  - String-patching shader literals in memory (`_sub()` in `engine.py`), concatenating GLSL without `#line`, and rebuilding geometry buffers on CPU every frame.
  - Subclassing a hardcoded film renderer (`GlassEngine(SceneEngine)`): scenes and custom shaders must be data/modules plugged into a general renderer, never inheritance hacks.
  - Driver-only shader cache (caused ~7 s cold compiles at every process start) and sleeping between frames / global locks.

---

## Part 3: Architectural Recommendations for `art-engine`

### 1. Where to draw the line between scene, renderer and GPU layer
Draw **two hard, one-way borders** (`Scene` → `Renderer` → `GPU`):
1. **Scene layer (pure CPU data + time evaluation, zero GPU types):** Owns the revisioned scene document, schema validation, and shot timeline/easing/strike evaluation at film time `t` (plus shutter interval `[t0, t1]` for motion blur). Outputs an immutable `FrameState` snapshot.
   - *Supported by:* `pbrt-v4/src/pbrt/scene.h` (`SceneEntity` + `AnimatedTransform`), `cycles/src/scene/devicescene.h` (clean separation of authored `Scene` from packed `DeviceScene`), `bevy/crates/bevy_render/src/lib.rs` (snapshot extraction boundary), and `C:/Developer/dunebike/work/banner/drop50/cli/drop.py` (`Store`).
2. **GPU layer (thin hardware abstraction, zero film/scene semantics):** Owns the device, memory allocator, buffers/textures/samplers, BLAS/TLAS acceleration structures, command submission, GPU timestamp queries, crash markers, and queue priority. It never imports scene, lighting, or SDF types.
   - *Supported by:* `blade/blade-graphics/src/traits.rs` (`ResourceDevice`, `CommandDevice`, `AccelerationStructureEncoder`), `blade/blade-graphics/src/vulkan/command.rs` (`TimingState`, `CrashHandler`), `kajiya/crates/lib/kajiya-backend/src/vulkan/device.rs`, `kajiya/crates/lib/kajiya-backend/src/vulkan/ray_tracing.rs`, and `gpu-allocator/src/vulkan/mod.rs`.
3. **Renderer layer (scene packing + passes):** Translates `FrameState` into flat GPU buffers (`DeviceScene` pattern: SDF parameter tables + moving stone transforms + BLAS/TLAS refit/build) and records the film's passes onto the render graph. **Preview and final execute the exact same renderer passes**—only resolution, SPP, and optional half-res/upscale toggles change.
   - *Supported by:* `cycles/src/scene/devicescene.h`, `Falcor/Source/Falcor/Scene/Scene.h` (unified triangle + SDF acceleration layout), `kajiya/crates/lib/kajiya/src/world_renderer.rs`, and `blade/blade-render/src/render/mod.rs`.

### 2. How passes and their resources are declared
Use a **compile-time-typed, per-frame builder render graph** (Kajiya/rend3 style) enriched with **Falcor's `Optional` and `Persistent` flags** and **Blade's struct-derived bindings**:
- Each pass declares reads/writes via typed handles (`rg.create(...)`, `pass.read(&h)`, `pass.write(&mut h)`), letting the graph compute barriers, alias transient memory, and **prune dead passes** automatically (e.g., skipping depth/normal/motion/mask AOV writes when not requested).
  - *Supported by:* `kajiya/crates/lib/kajiya-rg/src/graph.rs`, `kajiya/crates/lib/kajiya-rg/src/pass_builder.rs`, `rend3/rend3/src/graph/mod.rs`.
- Persistent cross-sample / cross-frame resources (accumulation buffers, cached GI/beam maps) are explicitly tagged `Persistent` / `Temporal` so the graph preserves them without aliasing. Optional AOVs are tagged `Optional`.
  - *Supported by:* `Falcor/Source/Falcor/RenderGraph/RenderPassReflection.h` (`Flags::Optional`, `Flags::Persistent`), `kajiya/crates/lib/kajiya/src/world_render_passes.rs` (`get_or_create_temporal`).
- Pass parameter bindings use reflected layouts or a `#[derive(ShaderData)]`-style binding struct + dynamic constant arena, avoiding manual descriptor boilerplate and stringly-typed Falcor plugin lookups.
  - *Supported by:* `blade/blade-macros/src/shader_data.rs`, `kajiya/crates/lib/kajiya-rg/src/hl.rs` (`SimpleRenderPass`, `ConstBlob`).

### 3. How shaders are shared, reloaded and how errors are mapped to files
- **Sharing without touching engine code:** Ship engine shader libraries (math, SDF primitives, noise, Sobol sampling, ray-query scene interface, fog/post) as importable modules plus a single host/device shared constant/struct header (or generated Rust→shader constants). Film-specific shaders live next to the film and import engine modules.
  - *Supported by:* `Falcor/Source/Falcor/Utils/HostDeviceShared.slangh`, `Falcor/Source/Falcor/Scene/SceneRayQueryInterface.slang`, `blade/blade-render/src/shader.rs` (`#use` Rust enum/constant injection).
- **Exact file:line error mapping:** Never blindly concatenate `#include` strings (which forces `blade/blade-render/src/shader.rs` to dump `_failure.wgsl` and breaks include line numbers in `kajiya/crates/lib/kajiya-backend/src/shader_compiler.rs`).
  - If the shader probe picks **Slang**, rely on Slang's native `SourceManager`/`SourceLoc` (`slang/source/compiler-core/slang-source-loc.h`, `slang/source/slang/slang-diagnostics.h`, `Falcor/Source/Falcor/Core/Program/ProgramManager.cpp`), which preserves original file/line/column across `import`s and macros.
  - If the shader probe picks **GLSL**, emit `#line 1 "<canonical_path>"` before every included chunk and restore `#line <n> "<parent>"` after it, then parse compiler diagnostics into structured `{file, line, col, message}` records for the JSON CLI.
- **Hot reload & killing the 7 s cold-start compile:**
  - Track the full transitive dependency set per shader (`blade/blade-asset/src/lib.rs` `Cooker::add_dependency`, `rust-gpu/crates/spirv-builder/src/depfile.rs`) and mark pipelines stale on file change (`kajiya/crates/lib/kajiya-backend/src/pipeline_cache.rs` `invalidate_stale_pipelines()`), keeping the last valid pipeline alive if recompilation fails.
  - Persist a content-addressed on-disk cache of compiled SPIR-V + Vulkan `VkPipelineCache` keyed by `(compiler_version, entry_source_hash, sorted_dependency_hashes, defines)` so short-lived CLI processes never pay cold driver compiles (`C:/Developer/dunebike/work/banner/drop50/cli/CLI_DESIGN.md`).

### 4. How samples, seeds and accumulation are organised in offline renderers
- **Pure stateless indexing for full determinism:** Every random number is a pure function of `(pixel_x, pixel_y, frame_index, sample_index, dimension, base_seed)` using Owen-scrambled Sobol-Burley or blue-noise Morton-indexed Sobol—never a mutable thread-local RNG whose state depends on scheduling order.
  - *Supported by:* `cycles/src/kernel/sample/pattern.h` (`path_rng_pixel_init`, `sobol_burley_sample_*D`, `blue_noise_indexing`), `pbrt-v4/src/pbrt/samplers.h` (`StartPixelSample(p, sampleIndex, dim)`), `mitsuba3/include/mitsuba/render/sampler.h`.
- **Sample-subset composability (preview = final, resume, multi-process):** Accept `(sample_offset, sample_count)` at the scheduler and shader level so rendering samples `[0..16)` produces the exact preview prefix of `[0..512)`, crashed frames resume at the next sample checkpoint, and a single firefly sample can be reproduced with `--sample-range s,1`.
  - *Supported by:* `cycles/src/integrator/render_scheduler.h` (`set_sample_params`), `pbrt-v4/src/pbrt/wavefront/integrator.cpp` (`--debugstart`).
- **Motion blur & DoF over time samples:** Spend the earliest (best-stratified) Sobol dimensions (`cycles/src/kernel/sample/pattern.h` comment lines 25–31) on pixel jitter, shutter time `u_t ∈ [0, 1]`, and lens `(u_x, u_y)`, interpolating camera and piece transforms over the shot's shutter interval (`pbrt-v4/src/pbrt/scene.h` `AnimatedTransform`).
- **High-precision accumulation + adaptive stopping:** Accumulate linear HDR radiance in `RGBA32F` (or compensated sum for high SPP, never `RGBA16F`), and optionally evaluate Cycles-style variance convergence at fixed power-of-two sample checkpoints (`adaptive_sampling_.align_samples` in `cycles/src/integrator/render_scheduler.cpp`) so deep-black regions stop early without visual bias.
  - *Supported by:* `Falcor/Source/RenderPasses/AccumulatePass/AccumulatePass.cpp` (`PrecisionMode`), `cycles/src/integrator/adaptive_sampling.h`, `cycles/src/integrator/render_scheduler.cpp`.

### 5. How tiles or short submissions keep a desktop usable
Combine three mechanisms under one `GentleMode` policy (with `full` speed simply raising the slice target and disabling pauses):
1. **Bounded spatial tiles × sample chunks:** Divide every frame into 64×64 tiles (or scanline bands) and small sample batches so no single command buffer risks Windows WDDM's ~2 s TDR kill.
   - *Supported by:* `cycles/src/integrator/work_tile_scheduler.h`, `pbrt-v4/src/pbrt/wavefront/integrator.cpp` (`scanlinesPerPass`), `B:/Archive/SIX-2026-12-24/kepler/worlds/gentle.py` (`class Tiles`).
2. **Closed-loop adaptive slice packing:** Measure each submitted slice's actual duration (via calibrated GPU timestamps or fence wall time) and dynamically adjust how many tiles/samples go into the next submission to hit a target duration—e.g., `8–12 ms` in gentle mode (with optional duty-cycle pause) vs `100–250 ms` in full-speed mode.
   - *Supported by:* `B:/Archive/SIX-2026-12-24/kepler/worlds/gentle.py` (`TARGET = 0.012`, per-tile learned share), `cycles/src/integrator/render_scheduler.cpp` (`calculate_num_samples_per_update()`), `blade/blade-graphics/src/vulkan/command.rs` (`TimingState`).
3. **OS/GPU priority + single-card lease:** Lower process priority (`BELOW_NORMAL_PRIORITY_CLASS`) and request a low-priority Vulkan queue when in gentle mode, plus coordinate multi-process renders through a single-card lockfile/lease with dead-PID and hung-driver recovery so concurrent workers never starve the desktop or collide on VRAM.
   - *Supported by:* `B:/Archive/SIX-2026-12-24/kepler/worlds/gentle.py` (`SetPriorityClass(..., 0x4000)`, `take()`/`release()`), `cycles/src/session/tile.h`.

### 6. Which crates would always change together — and Proposed Crate Map

Evaluating `docs/BRIEF.md`'s initial 15-crate brainstorm against the references shows **four merges** where splitting would cause constant lockstep edits without giving useful isolation:
1. **Merge `scene` + `timeline` → `art-scene`:** In `pbrt-v4/src/pbrt/scene.h` (`AnimatedTransform` on `SceneEntity`), `Falcor/Source/Falcor/Scene/Scene.h`, and `cycles/src/scene/devicescene.h`, time/shutter evaluation is inseparable from the scene schema. Whenever a new parameter becomes animatable or a shot cut changes camera/shutter state, both change together.
2. **Merge `gpu` + `accel` → `art-gpu`:** In `blade/blade-graphics/src/traits.rs` (`AccelerationStructureEncoder`), `kajiya/crates/lib/kajiya-backend/src/vulkan/ray_tracing.rs`, and `wgpu/wgpu-core/src/ray_tracing.rs`, BLAS/TLAS build/refit is a handful of commands on the exact same device, command encoder, scratch buffer, and barrier types as `gpu`. Splitting `accel` out only duplicates device plumbing.
3. **Merge `march` + `light and volume` + `post` → `art-render` (with internal modules):** In `kajiya/crates/lib/kajiya/src/renderers/`, `blade/blade-render/src/render/mod.rs`, and `cycles/src/integrator/`, all render passes share `FrameConstants`, `HitInfo`, ray payloads, SDF/solid scene buffers, and AOV targets. Separate crates would churn in lockstep on every shared shader struct change; internal modules (`march`, `solid`, `light_volume`, `accumulate`, `post`) keep it easy to open one file to extend one effect.
4. **Merge `output` + `check` → `art-output` (with `write`, `video`, `check` modules):** Both are pure-CPU image/EXR/color-space code with zero GPU dependency, and frame verification (`check`) reads the exact manifests, AOV layers, and PNG/EXR files produced by `output`. *(If a separate worker is assigned exclusively to checks, `art-check` can trivially be kept as a leaf crate depending only on `art-core`, with zero architectural coupling.)*

#### Proposed 10-Crate Workspace

| Crate | Owns | Depends on | Why this border exists (source backing) |
|---|---|---|---|
| `art-core` | Math (`glam`), film time/frame/shutter types, stable IDs, Sobol/hash sampling helpers, structured `ArtError { code, message, hint }` | *(none)* | Zero-I/O vocabulary crate (`rend3/rend3-types`, `wgpu/wgpu-types`, `drop.py` `DropError`). Almost never churns. |
| `art-scene` | Revisioned JSON `Store` (atomic save, `.history/`, diffs, `--expect-rev`), validation, shot timeline/easing/strikes → immutable `FrameState` | `art-core` | Merges `scene` + `timeline` (`pbrt-v4/src/pbrt/scene.h`, `drop.py` `Store`). Pure CPU; testable without GPU. |
| `art-shader` | Shader compilation (Slang/GLSL → SPIR-V), module search paths, reflection metadata, file:line error mapping, transitive dep tracking, on-disk cache, hot-reload watcher | `art-core` | Pure CPU compiler/cache layer (`Falcor/Source/Falcor/Core/Program/ProgramManager.h`, `slang/source/compiler-core/slang-source-loc.h`, `blade/blade-asset/src/lib.rs`). Unit-testable with zero GPU. |
| `art-gpu` | Device, allocator (`gpu-allocator`), buffers/textures/samplers, BLAS/TLAS build & refit, command encoding/submission, calibrated GPU timestamps, crash markers, queue priority | `art-core` | Merges `gpu` + `accel` (`blade/blade-graphics/src/traits.rs`, `blade/blade-graphics/src/vulkan/command.rs`, `kajiya/crates/lib/kajiya-backend/src/vulkan/ray_tracing.rs`). Keeps raw Vulkan/wgpu contained in one crate. |
| `art-graph` | Per-frame render graph, typed transient & `Persistent`/`Optional` resources, dead-pass pruning, automatic barriers, pipeline cache, per-pass GPU timing capture | `art-core`, `art-gpu`, `art-shader` | Separates scheduling/barriers from GPU driver code (`kajiya/crates/lib/kajiya-rg/src/graph.rs`, `Falcor/Source/Falcor/RenderGraph/RenderPassReflection.h`, `rend3/rend3/src/graph/mod.rs`). Testable against a dummy/noop GPU backend (`wgpu/wgpu-hal/src/noop`, `cycles/src/device/dummy`). |
| `art-render` | `DeviceScene` GPU packer (SDF params + instanced solid stones + BLAS/TLAS) and pass modules (`march`, `solid`, `light_volume`, `accumulate`, `post`) | `art-core`, `art-scene`, `art-shader`, `art-gpu`, `art-graph` | Merges `march` + `light/volume` + `post` (`kajiya/crates/lib/kajiya/src/renderers/`, `cycles/src/scene/devicescene.h`, `Falcor/Source/Falcor/Scene/Scene.h`). One place for preview=final rendering passes. |
| `art-output` | Off-render-thread atomic PNG/EXR writer (temp + rename), multi-layer AOVs, ffmpeg pipe, built-in frame checks (missing/corrupt, detail loss, brightness jumps, draft/reference diff) | `art-core` | Pure-CPU I/O + QA (`cycles/src/session/output_driver.h`, `vello/vello_tests`). Never blocks the GPU render thread. |
| `art-jobs` | Frame/tile/sample-subset scheduler, closed-loop gentle-mode slice budgeting, adaptive stopping, crash-resumable queue, single-card process lock | `art-core`, `art-scene`, `art-render`, `art-output` | Separates execution policy & desktop gentleness from shading (`cycles/src/session/session.h`, `cycles/src/integrator/render_scheduler.h`, `gentle.py`). |
| `art-cli` | Agent-first CLI binary (`noun verb`, `--json` envelope, `--dry-run`, `--expect-rev`, `doctor`, `render`, `check`, `bench`, `scene`), plus thin Python bridge / JSON schema export | `art-core`, `art-scene`, `art-shader`, `art-render`, `art-output`, `art-jobs` | Explicit owner requirement (`docs/BRIEF.md`, `C:/Developer/dunebike/work/banner/drop50/cli/CLI_DESIGN.md`). Thin orchestration shell over library crates. |
| `art-view` *(deferred)* | Optional live preview window (`winit`, swapchain/surface, flythrough camera, parameter gizmos) | `art-core`, `art-scene`, `art-gpu`, `art-render` | Keeps windowing completely out of headless batch renders (`kajiya/crates/bin/view`, `rend3/rend3-framework`, `cycles/src/session/display_driver.h`). Built only after first good offline frames. |

#### Parallelization Fit
Once `art-core` contracts and `art-gpu`/`art-shader` trait signatures are agreed, **5 workers can build disjoint crates in parallel** without file conflicts:
1. `art-scene` (scene store + timeline/easing/strikes)
2. `art-shader` (compiler + reflection + diagnostics + disk cache)
3. `art-gpu` (device + allocator + BLAS/TLAS + timestamps)
4. `art-output` (async atomic EXR/PNG + ffmpeg + frame QA checks)
5. `art-graph` (render graph + barriers + mock-GPU tests), followed immediately by `art-render`, `art-jobs`, and `art-cli`.

---

## Part 4: How language models compose 3D scenes

Read on 24 December 2026 for `docs/AGENT_WORKFLOW.md`. The numbers of the first eight rows were checked twice, by Hypatia and by Socrates, against the arXiv HTML text. No code was taken. Abbreviations: OOB = out-of-bound rate as LayoutGPT defines it, PSA = score for physically valid *and* fitting the request (0 to 100).

| Source | What was tested, on what | Result |
|---|---|---|
| LayoutGPT, [arXiv 2305.15393](https://arxiv.org/html/2305.15393), Table 5 | GPT-4 writes numerical boxes directly, 3D-FRONT rooms (423 bedrooms, 53 living rooms) | OOB 51 % in bedrooms, 64 % in living rooms |
| Holodeck, [arXiv 2312.09067](https://arxiv.org/html/2312.09067), Sec. 4.3, Table 1 | People rank four layouts of the same objects in four room types; the paper does not give the number of raters for this part | Mean reciprocal rank: relations with solver 0.706, at the wall 0.645, random without collision 0.369, coordinates from the model 0.364 |
| I-Design, [arXiv 2404.02838](https://arxiv.org/html/2404.02838), Table 3, Sec. 5 | Scene graph plus backtracking solver against LayoutGPT, 20 bedrooms and 20 living rooms, human votes | Preferred with 0.58 and 0.62. The authors name cases where the solver finds no place for an object |
| LayoutVLM, [arXiv 2412.02193](https://arxiv.org/html/2412.02193), Tables 2 and 5 | 11 room types x 3 rooms, up to 80 objects; starting numbers *and* relations, then an optimiser | PSA 58.8 against 18.0 (I-Design), 16.6 (LayoutGPT), 5.6 (Holodeck). Without relations 6.7, without starting numbers 41.0, without grid marks in the pictures shown to the model 46.0 |
| Holodeck 2.0, [arXiv 2508.05899](https://arxiv.org/html/2508.05899), Sec. 3.3, 4.2 | Relations, solver, and the solver's conflict sent back to the model; indoor and open scenes, human choice | 75 % and 76 % prefer the version with solver; without it PSA falls from 82.7 to 45.3 indoors, from 86.0 to 36.5 outdoors |
| SceneCraft, [arXiv 2403.01248](https://arxiv.org/html/2403.01248), Table 1 | Relation graph, then Blender code, then look and correct; 40 written orders with known constraints, 20 of them used for the evaluation | Constraint score 88.9, plain code 5.6. Parts removed one after the other: skill library 64.5, look-and-correct loop 26.1, relation graph 3.2 |
| BlenderGym, [arXiv 2504.01786](https://arxiv.org/html/2504.01786), Table 1 | 245 start and goal pairs, models edit Blender code | Placement error (Chamfer) 11.22 GPT-4o, 11.29 Claude 3.5 Sonnet, 1.53 people. Spending more tries on comparing pairs of pictures improved the choice (Sec. 4.3; read by Hypatia only) |
| VSI-Bench, [arXiv 2412.14171](https://arxiv.org/html/2412.14171), Sec. 4.2, 5.2 | Over 5000 questions on space and size from video | People 79 %, best model about 33 points lower; thinking in steps lowers size questions by 8 to 21 % |
| 3D-GPT, [arXiv 2310.12945](https://arxiv.org/html/2310.12945); BlenderAlchemy, [arXiv 2404.17672](https://arxiv.org/html/2404.17672) (opened by Hypatia only) | Models set parameters of ready generators; models improve materials in rounds | Parameters work inside the limits of the generator; BlenderAlchemy picks between two pictures at a time and can go back; it did not test this against judging single pictures |
| Toric space, Lino and Christie 2015, [abstract from the HAL interface](https://api.archives-ouvertes.fr/search/?q=halId_s:hal-01142876&fl=title_s,abstract_s&wt=json), DOI 10.1145/2766965; the PDF could not be opened | Camera from wishes on the screen for several targets | The abstract claims a compact form for size, place on screen, viewing angle and visibility. We did not check the mathematics and do not use it |

**What is proven, and how far.** Relations with a solver beat coordinates written by a model, in rooms with furniture, for language models of 2023 to 2025. Relations *with* rough numbers beat relations alone. Sending the conflict back helps. A model's eye is weak for size and distance.
**What is not proven.** None of the tests has a film camera, wishes on the screen, two scales in one picture, or a second change to the same scene. So the council ran its own small trial (`docs/council-agent-workflow.md`).
**We take:** few relations with metres and an escape to plain coordinates; a solver that never searches or guesses and names the conflict; numbers before pictures; marks and measures drawn into sheets; pictures compared in pairs.
**We leave:** search with a time limit, neural or gradient optimisers, solving for single stones, a picture as proof of place, size or contact.

## Where the samples of a frame go

`crates/rendom-look/slang/plan.slang` gives each tile samples in proportion to its noise. That this makes the error of the whole smallest for a given number of samples is a result of J. Neyman, "On the Two Different Aspects of the Representative Method", Journal of the Royal Statistical Society 97 (1934). The way it is laid out on the card (rounds that are always full, a line of samples whose neighbours go to different rounds) is our own; no code was taken.
