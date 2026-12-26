# References: Many Moving Pieces and Particles

Sources checked on disk under `../art-engine-refs/` (shallow clones, never inside this repository). Entries marked **ideas only** describe data models and algorithms strictly in our own words with no quoted code so builders can work from this document alone without opening those sources.

> **Acceptance decisions (24 December 2026); these override any speculative design below:**
> - No expression-tree compiler (`ExprModule`, `FieldExpr`) for now. An operator is a named shader function (built-in or film-supplied) with declared read/write attributes; the operator graph stays plain data.
> - Only `docs/measurements.md` counts for timings; memory sizes come from the final contract layouts in `docs/ARCHITECTURE.md`.

## Summary Table

| # | Project | Commit (`HEAD`) | Licence rule | Licence file(s) checked |
|---|---|---|---|---|
| 1 | `zenustech/zeno` (sparse) | `56c74cc3ef5ca5d0cc3a9d713f6e4e7788c45979` | **ideas only** | MPL-2.0 (`zeno/LICENSE`) |
| 2 | `blender/blender` (sparse: Geometry Nodes & attributes) | `198e0f583f3b55feb315929cad67cc8ce539c6b3` | **ideas only** | GPL-2.0-or-later (`blender/COPYING`, `blender/doc/license/GPL-license.txt`) |
| 3 | `djeedai/bevy_hanabi` | `e5d32795d0c1f70c5730661ddf79cb53d3ce3b6d` | **may be ported with notice** | MIT OR Apache-2.0 (`bevy_hanabi/LICENSE-MIT`, `bevy_hanabi/LICENSE-APACHE2`) |
| 4 | `NVIDIA/warp` | `39433fae3470d30b0de570652ebedbf2595583b2` | **may be ported with notice** | Apache-2.0 (`warp/LICENSE.md`) |
| 5 | `AcademySoftwareFoundation/openvdb` (with NanoVDB) | `d59cb0cbb4cc48a363d21892ed2ff0f216bdc4af` | **may be ported with notice** | Apache-2.0 (`openvdb/LICENSE`) |
| 6 | `dimforge/nexus` | `5a3ebf40cfbe67a61d1326ac01bf3abba18c8ba2` | **may be ported with notice** | Apache-2.0 (`nexus/LICENSE`) |
| 7 | `dimforge/khal` | `f35e3ef3551ad00c83038d180614acc4a2a87b80` | **may be ported with notice** | MIT OR Apache-2.0 (`khal/LICENSE-MIT.txt`, `khal/LICENSE-APACHE.txt`) |
| 8 | `dimforge/rapier` | `475caa3ff4646fd9a796b67d14116256f4962bc7` | **may be ported with notice** | Apache-2.0 (`rapier/LICENSE`) |
| 9 | `dimforge/salva` | `34eda88e559248f21e4dbbb5894a7df997d16fb3` | **may be ported with notice** | Apache-2.0 (`salva/LICENSE`) |
| 10 | `dimforge/wgsparkl` | `d857579f14ee09b3e80672c8c8727f0c89380e27` | **ideas only** | Field-of-use restricted Apache-2.0 (`wgsparkl/LICENSE`: free only for academic, robotics, video games, or AI; excludes blast simulation; commercial films require separate licence) |
| 11 | `newton-physics/newton` | `ec0c3c9a74a34d00fbd608c0107dc3f5fa497c9d` | **may be ported with notice** | Apache-2.0 (`newton/LICENSE.md`) |
| 12 | `NVIDIA-Omniverse/PhysX` (sparse) | `f87feb8a733d81fe168e427656bdcc11be104187` | **may be ported with notice** | BSD-3-Clause (`PhysX/LICENSE.md`; newer PhysX 5 headers carry Apache-2.0 SPDX tags) |
| 13 | `InteractiveComputerGraphics/SPlisHSPlasH` | `043c373094728d599f4b3999a043fe6520bae662` | **may be ported with notice** | MIT (`SPlisHSPlasH/LICENSE`) |
| 14 | `taichi-dev/taichi` (sparse) | `ba0e81dce559fb63a5958bf82feb1d00c55c02fe` | **may be ported with notice** | Apache-2.0 (`taichi/LICENSE`) |

## Part 1: Projects Checked

### 1. zenustech/zeno (sparse clone)
- **Commit:** `56c74cc3ef5ca5d0cc3a9d713f6e4e7788c45979`
- **Licence:** ideas only — MPL-2.0 (`zeno/LICENSE`). No code quoted below; concepts are restated in our own words.
- **Taken (ideas):** Separating synchronized CPU columnar attribute arrays (`zeno/include/zeno/types/AttrVector.h`) from packed GPU tiled layouts and flat instance transform buffers (`InstancingObject.h`, `projects/CUDA/Structures.hpp`); automatic injection of film time/frame constants into per-point expressions (`GlobalState.h`, `projects/ZenoFX/pw.cpp`); per-object change stamps in disk caches so static geometry is not rewritten per frame (`GlobalComm.h`).
- **Left & why:** Hand-rolled x64 SIMD assembly wrangle compiler (`ZenoFX/pw.cpp`: RENDOM runs Slang GPU compute); dynamic type-erased graph values and mutable UI runner state (`core/Graph.h`: offline determinism needs immutable typed snapshots).

### 2. blender/blender (sparse clone: Geometry Nodes & attributes)
- **Commit:** `198e0f583f3b55feb315929cad67cc8ce539c6b3`
- **Licence:** ideas only — GPL-2.0-or-later (`blender/COPYING`, `blender/doc/license/GPL-license.txt`). No code quoted below; concepts are restated in our own words.
- **Taken (ideas):** Typed columnar attribute storage with single-value broadcast and copy-on-write sharing (`blenkernel/BKE_attribute_storage.hh`, `BKE_attribute_enums.hh`); deduplicated prototype tables for instances with deterministic unique-ID derivation (`BKE_instances.hh`); deterministic area-weighted / Poisson surface scatter and copy-to-points (`nodes/geometry/nodes/node_geo_distribute_points_on_faces.cc`, `node_geo_instance_on_points.cc`); two-folder random-access bake cache splitting per-frame metadata from content-hash-deduplicated binary blobs (`BKE_bake_items_paths.hh`, `BKE_bake_items_serialize.hh`).
- **Left & why:** CPU multi-function evaluation (`functions/FN_field_evaluation.hh`) and Blender DNA serialization; full mesh/curve/grease-pencil domains (edge, corner, layer) — RENDOM keeps domains minimal (`Point`, `Instance`, `Detail`).

### 3. djeedai/bevy_hanabi
- **Commit:** `e5d32795d0c1f70c5730661ddf79cb53d3ce3b6d`
- **Licence:** may be ported with notice — MIT OR Apache-2.0 (`bevy_hanabi/LICENSE-MIT`, `bevy_hanabi/LICENSE-APACHE2`).
- **Taken:** Dead-attribute stripping + tightly aligned GPU render-struct packing (`src/attributes.rs`), indirect draw compaction (`src/render/effect_cache.rs`), and serializable graph-over-data layering (`src/graph/node.rs`) if a visual node view is ever added later.
- **Left & why:** Pure AoS storage during simulation/operator stages (wastes bandwidth when an operator touches 1–2 columns); Bevy ECS plumbing; fixed 3 MB (~131k particle) mergesort buffer (`src/render/sort.rs`: does not scale to 2M points); stateful real-time `Spawner` + `dt` stepping as default (RENDOM's main case is pure `f(film_time)`).

### 4. NVIDIA/warp
- **Commit:** `39433fae3470d30b0de570652ebedbf2595583b2`
- **Licence:** may be ported with notice — Apache-2.0 (`warp/LICENSE.md`).
- **Taken:** 1D GPU buffer-per-attribute SoA descriptors (`warp/native/array.h`); grouped 64-bit `(cell << 32 | group)` GPU spatial hash grid (`warp/native/hashgrid.h`); stateless hash-seeded 1D–4D Perlin noise with analytic gradients (`warp/native/noise.h`); `#line` source mapping during shader codegen (`warp/_src/codegen.py`); deterministic scatter-sort-reduce (`det_scatter_buf_t`) and two-phase counter replay (`det_counter_buf_t`) for bit-exact GPU atomics (`warp/native/deterministic.h`).
- **Left & why:** Python-to-CUDA/NVRTC runtime and automatic differentiation tape.

### 5. AcademySoftwareFoundation/openvdb (with NanoVDB)
- **Commit:** `d59cb0cbb4cc48a363d21892ed2ff0f216bdc4af`
- **Licence:** may be ported with notice — Apache-2.0 (`openvdb/LICENSE`).
- **Taken:** `PNanoVDB.h` + `.nvdb` single-buffer sparse volume format + Hierarchical DDA (`nanovdb/PNanoVDB.h`, `io/IO.h`, `math/HDDA.h`, `examples/ex_collide_level_set/nanovdb.cu`) for sparse smoke/SDF grids on GPU; bitmask group encoding (`openvdb/points/AttributeGroup.h`: named groups packed as bits in `u32`/`u64`); shared attribute descriptors + uniform-value compression (`AttributeSet.h`).
- **Left & why:** Dynamic per-frame CPU `PointDataGrid` tree rebuilds as primary point storage (flat GPU SoA arrays are simpler and faster for pure `f(t)` points; use NanoVDB for volumes/SDFs).

### 6. dimforge/nexus
- **Commit:** `5a3ebf40cfbe67a61d1326ac01bf3abba18c8ba2`
- **Licence:** may be ported with notice — Apache-2.0 (`nexus/LICENSE`).
- **Taken:** Chunk-based particle ownership (`src/state.rs`: never per-particle CPU arena handles at million scale) and bit-exact GPU determinism regression tests (`to_bits()` snapshot checks in `crates/nexus3d/tests/determinism.rs`).
- **Left & why:** Early-stage status and Rust-GPU shader coupling.

### 7. dimforge/khal
- **Commit:** `f35e3ef3551ad00c83038d180614acc4a2a87b80`
- **Licence:** may be ported with notice — MIT OR Apache-2.0 (`khal/LICENSE-MIT.txt`, `khal/LICENSE-APACHE.txt`).
- **Taken:** Typed `ShaderArgs` + push-constant compute dispatch binding pattern (`crates/khal/src/shader.rs`).
- **Left & why:** Multi-backend CUDA/Metal/WebGPU abstraction and `cargo-cuda`/Rust-GPU build stack.

### 8. dimforge/rapier
- **Commit:** `475caa3ff4646fd9a796b67d14116256f4962bc7`
- **Licence:** may be ported with notice — Apache-2.0 (`rapier/LICENSE`).
- **Taken:** Offline deterministic CPU rigid-body solver (`rapier3d` with `enhanced-determinism` forcing software `libm`, `serde-serialize` snapshots, `ModifiedRigidBodies` tracking) for baking colliding/piling pieces to per-frame caches.
- **Left & why:** CPU-only execution does not scale to 100k–1M active colliding pieces.

### 9. dimforge/salva
- **Commit:** `34eda88e559248f21e4dbbb5894a7df997d16fb3`
- **Licence:** may be ported with notice — Apache-2.0 (`salva/LICENSE`).
- **Taken:** Fixed-seed deterministic spatial hashing (`DeterministicState` FNV in `src/geometry/hgrid.rs`, never randomized `HashMap` iteration) and lockstep mask compaction across parallel SoA arrays (`src/object/fluid.rs`).
- **Left & why:** CPU-only SPH does not scale to millions of splash particles.

### 10. dimforge/wgsparkl
- **Commit:** `d857579f14ee09b3e80672c8c8727f0c89380e27`
- **Licence:** ideas only — field-of-use restricted Apache-2.0 (`wgsparkl/LICENSE`: free only for academic, robotics, video games, or AI; excludes blast simulation; other commercial uses such as art films require contacting dimforge). No code quoted below; concepts are restated in our own words.
- **Taken (ideas):** GPU sparse-block activation + prefix-sum + particle-binning + indirect workgroup dispatch pattern (`src/pipeline.rs`, `src/grid/grid.rs`) if GPU grid-particle fluids/smoke are built later.
- **Left & why:** All source code and shaders (restricted licence forbids free commercial film reuse).

### 11. newton-physics/newton
- **Commit:** `ec0c3c9a74a34d00fbd608c0107dc3f5fa497c9d`
- **Licence:** may be ported with notice — Apache-2.0 (`newton/LICENSE.md`).
- **Taken:** Separating static `Model` attributes (cached once per shot) from dynamic `State` attributes (recomputed per time `t` or stored per baked frame) (`newton/_src/sim/state.py`), plus reference-offsetting metadata when merging/instancing sub-scenes (`custom_attributes.py`).
- **Left & why:** Python/CUDA robotics articulation and tendon solvers.

### 12. NVIDIA-Omniverse/PhysX (sparse clone)
- **Commit:** `f87feb8a733d81fe168e427656bdcc11be104187`
- **Licence:** may be ported with notice — BSD-3-Clause (`PhysX/LICENSE.md`; newer PhysX 5 headers carry `SPDX-License-Identifier: Apache-2.0`).
- **Taken:** Offline fracture authoring contract (`blast/include/extensions/authoring/NvBlastExtAuthoringFractureTool.h`: slice once into normalized chunk meshes + rest transforms + bond graph, then animate chunks as instanced pieces); two-level coarse+sparse narrow-band SDF concept (`PxSDFBuilder.h`); sparse smoke raymarching alongside depth (`NvFlowRayMarch.hlsli`).
- **Left & why:** Linking C++/CUDA PhysX runtime or running per-frame GPU boolean fracture.

### 13. InteractiveComputerGraphics/SPlisHSPlasH
- **Commit:** `043c373094728d599f4b3999a043fe6520bae662`
- **Licence:** may be ported with notice — MIT (`SPlisHSPlasH/LICENSE`).
- **Taken:** Explicit `persist_in_cache` (`storeData`) flag per attribute (`FluidModel.h`) so scratch columns never hit disk; time-windowed shape-masked field regions (`AnimationField.h`).
- **Left & why:** CPU AVX SPH solvers and runtime string-expression parsing per particle.

### 14. taichi-dev/taichi (sparse clone)
- **Commit:** `ba0e81dce559fb63a5958bf82feb1d00c55c02fe`
- **Licence:** may be ported with notice — Apache-2.0 (`taichi/LICENSE`).
- **Taken:** Decoupling logical attribute references from physical storage layout (SoA in compute, packed AoS for rendering; `taichi/struct/snode_tree.h`, `ir/snode.h`).
- **Left & why:** Embedding Taichi's C++/LLVM/Python JIT compiler stack.

## Part 2: Design Decisions

### 1. Attribute & point storage
- **Domains:** `Point` (dust, sparks, control points), `Instance` (solid pieces referencing a prototype BLAS), `Detail` (per-collection scalars/bounds).
- **Columns:** Typed columnar SoA with `Single` broadcast compression and copy-on-write sharing on CPU, one 1D `StorageBuffer` per active non-constant column in GPU compute, then a final pack pass into `VkAccelerationStructureInstanceKHR` (64 B/piece) or compact point render structs.
- **Identity & groups:** Immutable `id: u32` assigned once at creation and never reassigned on compaction/culling/sorting (randomness hashes `(id, seed)`, never array index). Named groups packed as bits in `u32`/`u64` mask columns. Every attribute carries `Static` vs `Dynamic` and `Persist` flags.

### 2. Pure `f(film_time)` vs baked history

| Workload | Pure `f(t)` or baked history | Boundary |
|---|---|---|
| Scripted moving pieces (3k–1M) | **Pure `f(t)`** | Static rest/start poses + strike times evaluate `pos(t_s)` in any frame order with 0 B cache |
| Dust, snow, sparks (millions) | **Pure `f(t)` (~80 %); bake only for multi-bounce/fluid advection** | Ballistic drag + 4D curl noise around `(id, seed, birth, t)` needs no history |
| Procedural fields, scatter, offline fracture, copy-to-points | **Pure `f(t)`** | Author fracture chunks offline once; bake only stateful ODE force integration |
| Colliding/piling rigid bodies, splashes, smoke | **Bake once → pure per-frame read** | Fixed-substep deterministic bake (`rapier` `enhanced-determinism`, deterministic hash/atomics) |
| Hardware RT + distance field world | **Pure per-frame / per-sample TLAS build** | `t_hit = min(t_sdf, t_tlas)` unifies shadows, reflections, fog |

### 3. Simulation cache layout
Split per-frame atomic metadata (`meta/frame_NNNNNN.json`) from content-addressed 32-byte-aligned column blobs (`blobs/<hash>.bin`, deduplicating static columns across the whole shot) plus optional standalone `.nvdb` sparse volumes. Any single frame opens in O(1) without reading prior frames. Rough size scale (estimates; contract layouts govern): ~3–5 MB/frame raw for 100k dynamic pieces (~0.35–0.6 GB compressed per 240-frame shot), vs ~48–72 MB/frame raw for 2M baked dynamic points (~5–10 GB compressed) — confirming why only true history is baked.

### 4. Drawing millions of points without flicker
- Never rasterize raw 1-pixel `POINT_LIST` (causes sub-pixel strobing). Draw soft energy-conserving splats/billboards with minimum radius clamp (`alpha_eff = alpha * (r_projected / r_px)^2`), lit by the same shadow/fog shaders as the world. (Confirmed by `docs/measurements.md` section 9b/c: splats summed as integers cost 1.2 ms at 8 samples vs 31 ms and 2× noise in the ray structure.)
- **Order-independent (no sort):** additive emissive sparks/backlit dust (summed in integer/fixed order for bit-exactness), opaque depth-tested debris, and high-SPP stochastic transparency hashed by `(pixel, sample, stable_id)`.
- **Sort required:** only low-SPP single-pass alpha-blended dark smoke/soot — frustum-cull first, then dynamically sized GPU sort on 64-bit tie-broken key `(depth_u32 << 32) | stable_id` (never a fixed 131k buffer).

### 5. Deferred
Visual node editor UI (over plain-data operator graphs), GPU-native MPM/fluid/smoke physics (`nexus`/`PhysX`/sparse-block GPU grids), and live interactive fluid solvers.
