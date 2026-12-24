# Reference Study: Many Moving Pieces and Particles

This study examines 14 open-source procedural geometry, particle, sparse-volume, and physics projects cloned shallowly under `C:/Developer/art-engine-refs/` (never inside this repository). Its goal is to give the contracts author a checked, source-verified basis for designing how **RENDOM** describes, moves, stores, caches, and draws thousands to millions of pieces and points on one RTX 4090 (24 GB) alongside raymarched distance fields, following the five needs added to `docs/BRIEF.md` on 24 December 2026.

All repository paths below are relative to `C:/Developer/art-engine-refs/` and were opened and verified on disk. Entries marked **ideas only** describe data models and algorithms strictly in our own words with no quoted code so builders can work from this document alone without opening those sources.

---

## Summary Table

| # | Project | Commit (`HEAD`) | Licence rule | Licence file(s) checked | Depth |
|---|---|---|---|---|---|
| 1 | `zenustech/zeno` (sparse) | `56c74cc3ef5ca5d0cc3a9d713f6e4e7788c45979` | **ideas only** | MPL-2.0 (`zeno/LICENSE`) | Deep |
| 2 | `blender/blender` (sparse: Geometry Nodes & attributes) | `198e0f583f3b55feb315929cad67cc8ce539c6b3` | **ideas only** | GPL-2.0-or-later (`blender/COPYING`, `blender/doc/license/GPL-license.txt`) | Deep |
| 3 | `djeedai/bevy_hanabi` | `e5d32795d0c1f70c5730661ddf79cb53d3ce3b6d` | **may be ported with notice** | MIT OR Apache-2.0 (`bevy_hanabi/LICENSE-MIT`, `bevy_hanabi/LICENSE-APACHE2`) | Deep |
| 4 | `NVIDIA/warp` | `39433fae3470d30b0de570652ebedbf2595583b2` | **may be ported with notice** | Apache-2.0 (`warp/LICENSE.md`) | Deep |
| 5 | `AcademySoftwareFoundation/openvdb` (with NanoVDB) | `d59cb0cbb4cc48a363d21892ed2ff0f216bdc4af` | **may be ported with notice** | Apache-2.0 (`openvdb/LICENSE`) | Deep |
| 6 | `dimforge/nexus` | `5a3ebf40cfbe67a61d1326ac01bf3abba18c8ba2` | **may be ported with notice** | Apache-2.0 (`nexus/LICENSE`) | Short |
| 7 | `dimforge/khal` | `f35e3ef3551ad00c83038d180614acc4a2a87b80` | **may be ported with notice** | MIT OR Apache-2.0 (`khal/LICENSE-MIT.txt`, `khal/LICENSE-APACHE.txt`) | Short |
| 8 | `dimforge/rapier` | `475caa3ff4646fd9a796b67d14116256f4962bc7` | **may be ported with notice** | Apache-2.0 (`rapier/LICENSE`) | Short |
| 9 | `dimforge/salva` | `34eda88e559248f21e4dbbb5894a7df997d16fb3` | **may be ported with notice** | Apache-2.0 (`salva/LICENSE`) | Short |
| 10 | `dimforge/wgsparkl` | `d857579f14ee09b3e80672c8c8727f0c89380e27` | **ideas only** | Field-of-use restricted Apache-2.0 (`wgsparkl/LICENSE`: free only for academic, robotics, video games, or AI; excludes blast simulation; commercial films require separate licence) | Short |
| 11 | `newton-physics/newton` | `ec0c3c9a74a34d00fbd608c0107dc3f5fa497c9d` | **may be ported with notice** | Apache-2.0 (`newton/LICENSE.md`) | Short |
| 12 | `NVIDIA-Omniverse/PhysX` (sparse) | `f87feb8a733d81fe168e427656bdcc11be104187` | **may be ported with notice** | BSD-3-Clause (`PhysX/LICENSE.md`; newer PhysX 5 headers carry Apache-2.0 SPDX tags) | Short |
| 13 | `InteractiveComputerGraphics/SPlisHSPlasH` | `043c373094728d599f4b3999a043fe6520bae662` | **may be ported with notice** | MIT (`SPlisHSPlasH/LICENSE`) | Short |
| 14 | `taichi-dev/taichi` (sparse) | `ba0e81dce559fb63a5958bf82feb1d00c55c02fe` | **may be ported with notice** | Apache-2.0 (`taichi/LICENSE`) | Short |

---

## Part 1: Deep-Dive Reference Projects (Needs 1–3)

### 1. zenustech/zeno (sparse clone)
- **Commit:** `56c74cc3ef5ca5d0cc3a9d713f6e4e7788c45979`
- **Licence:** ideas only — MPL-2.0 (`zeno/LICENSE`). No code quoted below; concepts are restated in our own words.
- **How it solves our problem:**
  - **Columnar point and geometry attributes:** In `zeno/zeno/include/zeno/types/AttrVector.h`, a geometry domain stores one primary array for its core values (for vertices, 3D position) alongside a string-keyed dictionary of parallel typed arrays supporting scalar and 2-, 3-, and 4-component float and integer vectors. A synchronization helper resizes every attached attribute array whenever the base element count changes. In `zeno/zeno/include/zeno/types/PrimitiveObject.h`, one geometry object aggregates separate attribute containers for vertices, points, lines, triangles, quads, loops, polygons, edges, and texture coordinates, plus optional material and instancing attachments.
  - **Instancing payload:** In `zeno/zeno/include/zeno/types/InstancingObject.h`, instanced pieces are packed into a flat array of 4x4 transform matrices plus optional per-instance time offsets and baked vertex frame tables, with contiguous binary serialization for passing instances to the renderer.
  - **Declarative operator graph and frame time:** In `zeno/zeno/include/zeno/core/Graph.h`, operators are registered nodes stored in a string-keyed graph loaded from JSON, with named input/output socket bindings, keyframes, formula expressions, nested subgraphs, and dirty-state tracking. Global timing in `zeno/zeno/include/zeno/extra/GlobalState.h` separates frame index, substep index, frame duration, and elapsed frame time so nodes can distinguish per-frame evaluation from substepped simulation.
  - **Wrangle scripting compiled to SIMD loops:** In `zeno/projects/ZenoFX/pw.cpp`, a Houdini-style point wrangle inspects the primitive's existing attribute names and dimensions, injects built-in time and frame constants plus user scalar/vector parameters, compiles the short expression string into an intermediate representation and native SIMD loop, auto-creates any newly assigned output attributes, and runs in parallel across strided attribute channels.
  - **Tiled GPU storage and frame disk caching:** In `zeno/projects/CUDA/Structures.hpp` and `zeno/projects/CUDA/ZensimGeometry.h`, GPU-side simulation particles switch from per-attribute vectors to 32-element tiled columnar arrays (AoSoA with tile width 32 matching a warp) coupled with a linear BVH for fast GPU spatial queries. In `zeno/zeno/include/zeno/extra/GlobalComm.h`, frame caching manages an in-memory rolling window backed by per-frame disk dumps indexed by frame number and change stamps so unchanged objects can reference a base frame rather than being rewritten every frame.
- **What we take:**
  - Separating the CPU authoring representation (named columnar arrays synchronized to one element count) from a GPU-friendly tiled/packed layout and a flat instance transform buffer.
  - Auto-discovering read/written attributes in a compact expression stage and injecting film time and frame constants automatically.
  - Tracking per-object change stamps in a disk cache so static geometry is not duplicated across every frame.
- **What we leave and why:**
  - The custom x64 assembly wrangle compiler (`zeno/projects/ZenoFX/pw.cpp`): RENDOM needs GPU compute shaders (Slang/GLSL/WGSL) running on an RTX 4090, not a hand-rolled CPU x86 assembler.
  - Dynamic type-erased graph values and mutable global communication state (`zeno/zeno/include/zeno/core/Graph.h`, `zeno/zeno/include/zeno/extra/GlobalComm.h`): RENDOM's offline deterministic renderer needs immutable, typed frame snapshots rather than a stateful UI runner.

---

### 2. blender/blender (sparse clone: Geometry Nodes & attributes)
- **Commit:** `198e0f583f3b55feb315929cad67cc8ce539c6b3`
- **Licence:** ideas only — GPL-2.0-or-later (`blender/COPYING`, `blender/doc/license/GPL-license.txt`). No code quoted below; concepts are restated in our own words.
- **How it solves our problem:**
  - **Unified columnar attribute storage with single-value compression:** In `blender/source/blender/blenkernel/BKE_attribute_storage.hh` and `blender/source/blender/blenkernel/BKE_attribute_enums.hh`, every attribute has a unique name across all domains, an explicit domain (point, edge, face, corner, curve, instance, layer), a concrete value type (boolean, integers, floats, 2/3/4-vectors, 4x4 matrices, quaternions, byte/float colors, strings), and one of two internal storage representations: a full contiguous array OR a single broadcast value when every element holds the same value. Underlying buffers use implicit copy-on-write sharing so passing geometry through an operator never duplicates unmodified columns.
  - **Multi-component geometry sets and lightweight instancing:** In `blender/source/blender/blenkernel/BKE_geometry_set.hh`, a geometry set holds at most one implicitly shared component of each kind (mesh, point cloud, instances, volume, curves), making whole-set copies nearly free until a specific component is mutated. In `blender/source/blender/blenkernel/BKE_instances.hh`, instances store a deduplicated table of referenced prototypes, an integer prototype handle per instance, per-instance transforms, arbitrary instance-domain attributes, and a cached array of unique instance identifiers derived from the user's identifier attribute (handling collisions deterministically when user IDs repeat).
  - **Lazy Field DAGs evaluated in batches over selection masks:** In `blender/source/blender/functions/FN_field.hh` and `blender/source/blender/functions/FN_field_evaluation.hh`, per-element computations are not eagerly materialized into temporary arrays at every node. Instead, operators build a directed acyclic graph of pure field inputs, inline small constants, and pure operations. A batch evaluator first computes an optional boolean selection field into a compact index mask, then compiles all requested output fields sharing that context into a single fused procedure so common sub-expressions run once and unselected elements are skipped.
  - **Concrete scatter and copy-to-points semantics:** In `blender/source/blender/nodes/geometry/nodes/node_geo_distribute_points_on_faces.cc`, surface scattering supports both pure area-weighted random distribution (using deterministic per-triangle prefix counts and a seed) and Poisson-disk minimum-distance sampling, outputting point positions alongside surface normals and aligned rotations. In `blender/source/blender/nodes/geometry/nodes/node_geo_instance_on_points.cc`, copy-to-points evaluates selection, prototype index, rotation, and scale fields in one pass, deduplicates referenced prototypes into an instance table, composes each instance's 4x4 transform from point position/rotation/scale, and propagates point attributes onto the instance domain.
  - **Random-access deduplicated bake cache:** In `blender/source/blender/blenkernel/BKE_bake_items_paths.hh` and `blender/source/blender/blenkernel/BKE_bake_items_serialize.hh`, simulation and node bakes split cleanly into a metadata directory (one small metadata file per frame or subframe, enabling O(1) random access to any frame alone) and a shared binary blob directory. Each attribute buffer is recorded as a named blob file plus byte range. Both runtime implicit-sharing pointers (with version counters) and content hashes are deduplicated on write and cached on read, so static attributes and unchanged meshes are stored once across the whole timeline.
- **What we take:**
  - The entire **conceptual data model**: typed domains (at minimum `Point`, `Instance`, `Detail`), columnar storage with single-value broadcast and copy-on-write sharing, deduplicated prototype tables for instances, and deterministic unique-ID derivation.
  - **Lazy Field DAGs** evaluated over selection masks: this cleanly separates *what* an operator computes (portable plain text / Rust / future node UI) from *how* it executes (fused into one GPU compute shader in RENDOM instead of a CPU multi-function procedure).
  - The **two-folder bake cache design** (per-frame metadata + content-hash-deduplicated binary blobs), which solves out-of-order single-frame rendering and keeps static attributes from bloating disk caches.
- **What we leave and why:**
  - CPU-only multi-function execution and Blender DNA file serialization (`blender/source/blender/functions/FN_field_evaluation.hh`, `blender/source/blender/blenkernel/BKE_attribute_storage.hh`): RENDOM evaluates its fields on the GPU via compute shaders and stores scenes in clean versioned JSON/binary contracts.
  - Blender's full mesh/curve/grease-pencil editing domains (edge, corner, layer): RENDOM's core worlds are raymarched SDFs plus solid instanced pieces and point clouds; keeping domains minimal (`Point`, `Instance`, `Detail`) avoids huge complexity.

---

### 3. djeedai/bevy_hanabi
- **Commit:** `e5d32795d0c1f70c5730661ddf79cb53d3ce3b6d`
- **Licence:** may be ported with notice — MIT OR Apache-2.0 (`bevy_hanabi/LICENSE-MIT`, `bevy_hanabi/LICENSE-APACHE2`).
- **How it solves our problem:**
  - **Typed attribute layout packed for GPU alignment:** `bevy_hanabi/src/attributes.rs` defines `Attribute` (unique name + `ValueType` + default) and builds a `ParticleLayout` that packs active attributes into a tight WGSL-aligned AoS `struct Particle` (for example, `vec3<f32>` position + `f32` age + `vec3<f32>` velocity + `f32` lifetime = 32 bytes with zero padding waste). Only attributes actually referenced by active modifiers are included in the generated struct.
  - **Dual Expression IR + Optional Node Graph:** `bevy_hanabi/src/graph/expr.rs` stores all expressions (`LiteralExpr`, `BuiltInExpr`, `AttributeExpr`, `PropertyExpr`, unary/binary ops) in a flat arena `Module` indexed by copyable `ExprHandle`s (`NonZeroU32`, serialized as `"#1"`, `"#42"`), paired with an ergonomic Rust `ExprWriter` DSL. `bevy_hanabi/src/graph/node.rs` layers an optional serializable `Graph` of `Node`s and typed `SlotDef`s strictly *on top of* the Expression API, proving that a text/Rust code-first IR can support a visual node editor later without rewriting the runtime.
  - **Modifiers lowering to templated GPU shaders:** `bevy_hanabi/src/modifier/mod.rs` splits modifiers into `Init`, `Update`, and `Render` contexts, each declaring required `Attribute`s and emitting shader code fragments (e.g., radial surface attraction with a damping shell in `bevy_hanabi/src/modifier/force.rs` `ConformToSphereModifier`). Templates `bevy_hanabi/src/render/vfx_update.wesl` and `bevy_hanabi/src/render/vfx_render.wesl` splice `{{ATTRIBUTES}}`, `{{PROPERTIES}}`, and modifier code into unified compute and render shaders, using indirect dispatch/draw buffers and slab sub-allocation (`bevy_hanabi/src/render/effect_cache.rs`).
  - **GPU sorting pipeline and its limits:** `bevy_hanabi/src/render/sort.rs` implements a multi-pass GPU block sort + mergesort (`sort_fill` → `sort` → `sort_merge` → `sort_copy`) operating on dual-key `(key, key2, value)` entries (12 B/entry, ping-ponged) to sort particles by depth or ribbon order before rendering. Notably, `SortBindGroups::SORT_BUFFER_BYTE_SIZE` is hardcoded to `3 * 1024 * 1024` bytes (~131k particles max), showing why fixed sort slabs do not scale to 2M points without dynamic sizing or order-independent rendering.
- **What we take:**
  - The **arena-indexed `ExprHandle` + `Module` + `ExprWriter` IR** (`bevy_hanabi/src/graph/expr.rs`) with an optional future `Graph`/`Node`/`Slot` frontend (`bevy_hanabi/src/graph/node.rs`): directly answers how RENDOM stays plain text/Rust today while remaining node-editor-ready.
  - **Dead-attribute stripping + GPU struct packing** (`bevy_hanabi/src/attributes.rs`) for the final compact render-vertex / instance buffer, plus indirect draw compaction (`bevy_hanabi/src/render/effect_cache.rs`).
  - **Shader-template / codegen lowering** (`bevy_hanabi/src/render/vfx_update.wesl`, `bevy_hanabi/src/render/vfx_render.wesl`) so an arbitrary chain of modifiers compiles into one fused compute dispatch with zero intermediate buffer round-trips.
- **What we leave and why:**
  - Pure AoS storage for simulation/operator stages (`bevy_hanabi/src/attributes.rs`): AoS is great for final rendering when a vertex shader reads all fields at once, but wastes memory bandwidth during multi-stage procedural operators that only touch 1–2 attributes.
  - Bevy ECS/asset/reflection plumbing, hardcoded custom attribute slots (`F32_0..F32_7`), and the fixed 3 MB (~131k particle) mergesort buffer (`bevy_hanabi/src/render/sort.rs`).
  - Stateful real-time `Spawner` + frame-delta `dt` stepping as the default paradigm: RENDOM's main case is pure `f(film_time)`.

---

### 4. NVIDIA/warp
- **Commit:** `39433fae3470d30b0de570652ebedbf2595583b2`
- **Licence:** may be ported with notice — Apache-2.0 (`warp/LICENSE.md`).
- **How it solves our problem:**
  - **Flat multi-dimensional GPU arrays (SoA by default):** `warp/warp/native/array.h` defines lightweight strided device descriptors (`ARRAY_TYPE_REGULAR`, `INDEXED`, `FABRIC`) passed by value into GPU kernels. Every particle attribute (positions, velocities, colors, IDs) is simply its own 1D typed array, giving coalesced GPU reads/writes and trivial interop with zero struct-packing rigidity.
  - **Source-preserving kernel compilation:** `warp/warp/_src/codegen.py` parses high-level kernel ASTs and emits GPU C++/CUDA with cached `#line <lineno> "<filename>"` directives (`_format_line_directive`), preserving exact file and line diagnostics back to user source—the same discipline RENDOM needs when generating shaders from operator graphs.
  - **GPU spatial primitives (HashGrid, BVH, NanoVDB Volumes, Noise):**
    - `warp/warp/native/hashgrid.h` builds a grouped spatial hash grid (`point_cells`, `point_ids`, `point_keys`, `cell_starts`, `cell_ends`) using a 64-bit composite sort key `((uint64_t)cell << 32) | (uint32_t)group` (`hash_grid_point_key`), allowing O(1) cell neighbor queries filtered by group in pure GPU compute.
    - `warp/warp/native/bvh.h` provides GPU LBVH/SAH BVH construction and refit with shared-memory traversal stacks (`BVH_SHARED_STACK`).
    - `warp/warp/native/volume.h` embeds `nanovdb/PNanoVDB.h` directly to sample sparse 3D SDFs and velocity volumes with closest/trilinear interpolation (`CLOSEST`, `LINEAR`) on GPU.
    - `warp/warp/native/noise.h` provides clean, stateless, hash-seeded 1D–4D Perlin gradient noise and analytic derivatives (`smootherstep_gradient`, `interpolate_gradient_3d`) directly usable in shaders without lookup textures.
  - **Bit-exact GPU determinism for atomic scatters:** `warp/warp/native/deterministic.h` solves the hardest problem in GPU simulation caching: non-deterministic floating-point atomic accumulation. In deterministic mode, `atomic_add` writes `(dest_index, thread_id, value)` records into a `det_scatter_buf_t`, sorts them into a fixed canonical order, and reduces them deterministically; consumed-return counters run a two-phase count + prefix-scan replay (`det_counter_buf_t`).
- **What we take:**
  - **Columnar 1D GPU buffer-per-attribute** layout (`warp/warp/native/array.h`) for compute operator evaluation.
  - **Grouped 64-bit `(cell << 32 | group)` spatial hash grid** (`warp/warp/native/hashgrid.h`) when neighbor search or group-filtered attraction is needed on GPU.
  - **Stateless hash-seeded 3D/4D noise with analytic gradients** (`warp/warp/native/noise.h`) and `#line` source mapping during shader generation (`warp/warp/_src/codegen.py`).
  - **Deterministic scatter-sort-reduce pattern** (`warp/warp/native/deterministic.h`) for any optional GPU simulation pass that accumulates forces or spawns particles via atomics.
- **What we leave and why:**
  - Python-to-CUDA/NVRTC runtime and automatic differentiation tape (`warp/warp/_src/codegen.py`, `array.h` adjoint checks): RENDOM is a Rust + Vulkan/Slang offline film engine, not a Python differentiable physics compiler.

---

### 5. AcademySoftwareFoundation/openvdb (with NanoVDB)
- **Commit:** `d59cb0cbb4cc48a363d21892ed2ff0f216bdc4af`
- **Licence:** may be ported with notice — Apache-2.0 (`openvdb/LICENSE`).
- **How it solves our problem:**
  - **Single-buffer linearized sparse VDB tree for GPU:** `openvdb/nanovdb/nanovdb/NanoVDB.h` linearizes OpenVDB's 5-4-3 tree (Root → 32³ Upper Internal → 16³ Lower Internal → 8³ Leaf) into one 32-byte-aligned contiguous byte buffer (`GridData` 672 B + `TreeData` 64 B + Root + Internal + Leaf + `GridBlindMetaData` 288 B + arbitrary blind data arrays). Because every internal link is a byte offset rather than a raw pointer, a grid is uploaded to the GPU with a single `memcpy`/transfer and zero deserialization.
  - **Pointer-less shader access + Hierarchical DDA raymarching:** `openvdb/nanovdb/nanovdb/PNanoVDB.h` ports the entire reader to pointer-less C99/GLSL/HLSL (directly usable in Slang/GLSL compute and ray-query shaders via `uint32_t` storage buffers), with built-in Hierarchical DDA (`openvdb/nanovdb/nanovdb/math/HDDA.h`) that skips empty 32³/16³/8³ tree nodes during raymarching.
  - **SDF collision and gradient queries on GPU:** `openvdb/nanovdb/nanovdb/examples/ex_collide_level_set/nanovdb.cu` shows particle-vs-level-set collision directly on a NanoVDB `FloatGrid`: transform world position via `worldToIndexF`, check narrow-band activity with a per-thread `ReadAccessor`, read signed distance, compute surface normal via 3-tap finite differences, and reflect/project the particle.
  - **Self-contained binary cache I/O:** `openvdb/nanovdb/nanovdb/io/IO.h` stores one or more named grids per file (optionally ZIP or BLOSC compressed, or raw zero-copy buffer dumps), making per-frame `.nvdb` files ideal standalone caches for baked smoke, water surfaces, or complex baked SDFs.
  - **Voxel-bucketed columnar points and bitmask groups (OpenVDB Points):** `openvdb/openvdb/openvdb/points/PointDataGrid.h`, `AttributeSet.h`, and `AttributeGroup.h` store points spatially bucketed into 8³ VDB leaf nodes with shared attribute descriptors, columnar `AttributeArray`s (supporting uniform/single-value compression and quantized 16-bit local positions), and **compact bitmask groups** (`GroupType = uint8_t`, packing 8 named groups per byte with zero string overhead per point).
- **What we take:**
  - **`PNanoVDB.h` + `.nvdb` format** (`openvdb/nanovdb/nanovdb/PNanoVDB.h`, `io/IO.h`, `math/HDDA.h`) as RENDOM's standard GPU representation and per-frame disk cache for sparse volumes (smoke, complex baked SDF colliders, velocity fields) — bridging raymarching and particles cleanly.
  - **Bitmask group encoding** (`openvdb/openvdb/openvdb/points/AttributeGroup.h`): store named groups as bits inside one or more `u32`/`u64` group-mask columns rather than per-point strings or separate index lists.
  - **Shared attribute descriptors + uniform-value compression** (`openvdb/openvdb/openvdb/points/AttributeSet.h`).
- **What we leave and why:**
  - Full CPU C++ OpenVDB dynamic topology mutation (`PointDataGrid` tree rebuilding every frame on CPU) as our primary point store: for RENDOM's main case (pure `f(t)` flying pieces and dust), flat GPU SoA arrays are far simpler and faster than maintaining a VDB tree of points; use NanoVDB specifically for *volumetric grids/SDFs*.

---

## Part 2: Short Reference Entries (Optional History, Physics, Fracture, GPU Compute)

### 6. dimforge/nexus
- **Commit:** `5a3ebf40cfbe67a61d1326ac01bf3abba18c8ba2`
- **Licence:** may be ported with notice — Apache-2.0 (`nexus/LICENSE`).
- **How it solves our problem:** GPU-native Rust multiphysics (`nexus/Cargo.toml`, `nexus/README.md`) combining rigid-body dynamics (`nexus_rbd3d`) and Material Point Method particles (`nexus_mpm3d`) with one-way/two-way coupling. `nexus/src/state.rs` avoids per-particle handles (too costly at MPM scale) and instead addresses particles by `NexusParticleChunk` alongside pre-allocated `NexusCapacities`. `nexus/crates/nexus3d/tests/determinism.rs` tests bit-exact GPU determinism (`a.to_bits() != b.to_bits()`) across RBD, MPM, coupled, and 93k-body scenes.
- **What we take:** Chunk-based particle ownership (never per-particle CPU arena handles at million scale) and bit-exact GPU determinism regression tests (`to_bits()` snapshot comparison).
- **What we leave and why:** Heavy early development status and Rust-GPU shader coupling (`nexus/README.md`); RENDOM defers choosing a GPU physics engine until after the tower proof.

### 7. dimforge/khal
- **Commit:** `f35e3ef3551ad00c83038d180614acc4a2a87b80`
- **Licence:** may be ported with notice — MIT OR Apache-2.0 (`khal/LICENSE-MIT.txt`, `khal/LICENSE-APACHE.txt`).
- **How it solves our problem:** Cross-backend GPU compute launcher (`khal/Cargo.toml`: WebGPU + CUDA/NVRTC + Metal). `khal/crates/khal/src/shader.rs` defines typed `ShaderArgs<'b>` and `ShaderArgsType` traits (derived via `#[derive(ShaderArgs)]` with `#[bind(...)]` and `#[push_constant]`) so GPU compute dispatches validate binding layouts and workgroup sizes at compile time.
- **What we take:** The typed `ShaderArgs` + push-constant dispatch contract idea (consistent with Blade's `ShaderData` from `docs/references.md`) for clean Rust-to-compute-shader binding.
- **What we leave and why:** Multi-backend CUDA/Metal/WebGPU abstraction and `cargo-cuda` / Rust-GPU shader build machinery (`khal/Cargo.toml`): RENDOM targets one RTX 4090 via Vulkan/Slang.

### 8. dimforge/rapier
- **Commit:** `475caa3ff4646fd9a796b67d14116256f4962bc7`
- **Licence:** may be ported with notice — Apache-2.0 (`rapier/LICENSE`).
- **How it solves our problem:** Mature pure-Rust CPU rigid-body engine. `rapier/src/dynamics/rigid_body_set.rs` manages bodies in a generational `Arena<RigidBody>` with dirty-change tracking (`ModifiedRigidBodies`), and `rapier/crates/rapier3d/Cargo.toml` provides both `serde-serialize` (whole-world snapshots) and `enhanced-determinism` (forcing software `libm` across platforms).
- **What we take:** Ready-made candidate for Phase-2 optional offline CPU rigid-body baking (Need 4: a few thousand colliding/piling stones baked to RENDOM's per-frame cache) with deterministic math (`enhanced-determinism`).
- **What we leave and why:** CPU-only execution does not scale to 100k–1M active colliding pieces, and real-time simulation is deferred until after the tower proof.

### 9. dimforge/salva
- **Commit:** `34eda88e559248f21e4dbbb5894a7df997d16fb3`
- **Licence:** may be ported with notice — Apache-2.0 (`salva/LICENSE`).
- **How it solves our problem:** Pure-Rust CPU SPH fluid solver. `salva/src/object/fluid.rs` stores particle attributes in clean SoA `Vec`s (`positions`, `velocities`, `accelerations`, `volumes`, `deleted_particles` mask compacted in lockstep) and `salva/src/geometry/hgrid.rs` uses a spatial hash grid seeded with a fixed `DeterministicState` FNV hasher (never randomized `HashMap` iteration).
- **What we take:** Deterministic fixed-seed spatial hashing (`DeterministicState`) and mask-based batch compaction across parallel SoA attribute arrays (`apply_particles_removal`).
- **What we leave and why:** CPU-only SPH is too slow for millions of splash particles; kept only as a small-scale Rust SPH reference if Need 4 ever wants CPU prototyping.

### 10. dimforge/wgsparkl
- **Commit:** `d857579f14ee09b3e80672c8c8727f0c89380e27`
- **Licence:** ideas only — field-of-use restricted Apache-2.0 (`wgsparkl/LICENSE`: free only for academic, robotics, video games, or AI; excludes blast simulation; other commercial uses such as art films require contacting dimforge). No code quoted below; concepts are restated in our own words.
- **How it solves our problem:** Implements GPU Material Point Method (snow, sand, elastic/plastic splash, coupled with rigid bodies) using WebGPU compute pipelines. In `wgsparkl/src/pipeline.rs`, a simulation step chains explicit compute stages (sparse grid reset, block activation, prefix sum, particle sorting, particle-to-grid transfer, grid update, grid-to-particle transfer, and rigid-body impulse coupling) with optional shader hot-reloading. In `wgsparkl/src/grid/grid.rs`, a sparse block hash table is rebuilt on the GPU each step by clearing hash entries, having particles mark active blocks, and sorting particles into block-coherent order before scatter-gather transfers.
- **What we take:** The high-level GPU sparse-block activation + prefix-sum + particle-binning pipeline pattern (using indirect workgroup dispatch over only active spatial blocks) if RENDOM later implements GPU grid-particle fluids or smoke.
- **What we leave and why:** All source code and shaders (restricted licence forbids free commercial film reuse), plus full MPM constitutive solvers which belong to deferred Need 4.

### 11. newton-physics/newton
- **Commit:** `ec0c3c9a74a34d00fbd608c0107dc3f5fa497c9d`
- **Licence:** may be ported with notice — Apache-2.0 (`newton/LICENSE.md`).
- **How it solves our problem:** GPU physics framework built on NVIDIA Warp. `newton/newton/_src/sim/state.py` cleanly separates static scene topology (`Model`) from time-varying flat GPU arrays (`State`: `particle_q`, `particle_qd`, `body_q`, `body_qd`), enabling double-buffered `step(state_in, state_out)` evaluation. `newton/newton/_src/sim/custom_attributes.py` defines `CustomAttribute` metadata with explicit `(name, dtype, frequency/domain, assignment [MODEL vs STATE], namespace, references)` so user-declared attributes automatically travel through scene merging, replication, and solver steps.
- **What we take:** Splitting **static `Model` attributes** (written once per shot, cached once on disk) from **dynamic `State` attributes** (recomputed at time `t` or stored per frame in a bake), plus `CustomAttribute.references` semantics for offsetting entity indices when merging/instancing sub-scenes.
- **What we leave and why:** Python/CUDA/robotics articulation and tendon solvers (`newton/newton/_src/sim/state.py`), which are outside art-film rendering.

### 12. NVIDIA-Omniverse/PhysX (sparse clone)
- **Commit:** `f87feb8a733d81fe168e427656bdcc11be104187`
- **Licence:** may be ported with notice — BSD-3-Clause (`PhysX/LICENSE.md`; newer PhysX 5 headers carry `SPDX-License-Identifier: Apache-2.0`).
- **How it solves our problem:** Three directly relevant subsystems live in one permissive repo:
  - **GPU PBD particles & SDF builder:** `PhysX/physx/include/PxPBDParticleSystem.h` exposes host/device mirrored GPU buffers and stage callbacks (`onBegin`, `onAdvance`, `onPostSolve`), while `PhysX/physx/include/PxSDFBuilder.h` builds both dense and two-level sparse narrow-band 3D SDF textures (coarse dense background + quantized sparse subgrid blocks) on GPU from triangle meshes.
  - **Offline mesh fracture (`blast`):** `PhysX/blast/include/extensions/authoring/NvBlastExtAuthoringFractureTool.h` implements Voronoi/boolean/cutout mesh fracturing into a hierarchy of `ChunkInfo` pieces with normalized unit-cube local meshes, `TransformST` rest transforms, and inter-chunk bond graphs.
  - **Sparse GPU smoke raymarching (`flow`):** `PhysX/flow/include/nvflowext/shaders/NvFlowRayMarch.hlsli` raymarches sparse multi-block smoke/fire volumes directly in HLSL shaders alongside depth buffers.
- **What we take:** The **offline fracture authoring contract** (fracture a tower wall/stone *once* into chunk meshes + rest transforms + bond graph, then animate chunks as instanced pieces at render time) and the **two-level coarse+sparse SDF** idea for complex mesh colliders.
- **What we leave and why:** C++/CUDA PhysX runtime integration and real-time game scene locks: too heavy to link into RENDOM's core workspace; only algorithms/offline authoring tools are relevant later.

### 13. InteractiveComputerGraphics/SPlisHSPlasH
- **Commit:** `043c373094728d599f4b3999a043fe6520bae662`
- **Licence:** may be ported with notice — MIT (`SPlisHSPlasH/LICENSE`).
- **How it solves our problem:** Reference CPU SPH fluid library. `SPlisHSPlasH/SPlisHSPlasH/FluidModel.h` registers arbitrary named particle fields (`FieldDescription` with `name`, `FieldType`, accessor, and a `storeData` flag controlling which fields are exported to disk caches). `SPlisHSPlasH/SPlisHSPlasH/AnimationField.h` applies time-windowed (`m_startTime`, `m_endTime`), shape-masked (`inBox`, `inSphere`, `inCylinder`) math-expression fields directly to named particle attributes.
- **What we take:** Marking attributes with an explicit `persist_in_cache` (`storeData`) flag so transient scratch columns are never dumped to disk, and time-windowed shape-masked field regions for localized art-directed forces.
- **What we leave and why:** CPU-bound AVX SPH solvers and runtime string-expression parsing per particle.

### 14. taichi-dev/taichi (sparse clone)
- **Commit:** `ba0e81dce559fb63a5958bf82feb1d00c55c02fe`
- **Licence:** may be ported with notice — Apache-2.0 (`taichi/LICENSE`).
- **How it solves our problem:** Decouples computation from memory layout via hierarchical `SNode` trees (`taichi/taichi/struct/snode_tree.h`, `taichi/taichi/ir/snode.h`) that map virtual multi-dimensional indices onto dense, bitmasked, pointer-sparse, SoA, or AoS buffers backed by one contiguous allocation, compiling kernels to SPIR-V/Vulkan/CUDA.
- **What we take:** The core insight of **decoupling operator expressions from physical memory layout** — operators refer to logical attributes (`@pos`, `@vel`, `@color`), while the runtime chooses SoA buffers for compute passes and packed AoS for rendering.
- **What we leave and why:** Embedding Taichi's C++/LLVM/Python JIT compiler stack into a lean Rust engine.

---

## Part 3: Recommendations for RENDOM

> **Decisions at acceptance (Lovelace, 24 December 2026); they take precedence over the text below:**
> - No compiler that fuses expression trees (`ExprModule`, `FieldExpr`) for now. An operator is a named shader function, built in or supplied by the film, with declared attributes it reads and writes. The operator graph stays plain data, with room for expressions later.
> - All times in this part are estimates. Only `docs/measurements.md` counts.
> - Memory sizes are computed from the final layout in the contracts, not taken from here.

### 1. How points and their attributes are stored (CPU and GPU)

**Recommendation:** Use a **typed columnar SoA table (`AttributeTable`) with explicit domains, single-value compression, stable monotonic IDs, and bitmask groups** on CPU and in GPU compute stages, then run a final **pack pass into tight AoS render/TLAS structs** right before ray tracing or point drawing.

- **Domains:** Keep only three domains at launch: `Point` (dust, sparks, control points), `Instance` (solid flying pieces referencing a mesh/BLAS prototype), and `Detail` (per-collection scalars/bounds). *(Supported by `blender/source/blender/blenkernel/BKE_attribute_enums.hh`, `blender/source/blender/blenkernel/BKE_instances.hh`, `newton/newton/_src/sim/custom_attributes.py`.)*
- **Names & Types:** Attributes are uniquely named ASCII identifiers (`pos`, `rot`, `scale`, `vel`, `id`, `seed`, `birth`, `group`, `color`, `radius`, `mesh_id`) with a closed GPU-friendly type set: `f32`, `vec2f`, `vec3f`, `vec4f`, `quat` (4×`f32`), `u32`, `i32`, `f16x4`, `mat3x4`. Each attribute carries two metadata flags: **`Static` vs `Dynamic`** (whether it varies with film time `t`) and **`Persist`** (whether it is written to a bake cache). *(Supported by `blender/source/blender/blenkernel/BKE_attribute_storage.hh`, `bevy_hanabi/src/attributes.rs`, `newton/newton/_src/sim/state.py`, `SPlisHSPlasH/SPlisHSPlasH/FluidModel.h`.)*
- **CPU storage (SoA + Single + CoW):** Each column is either `Column::Single(Value)` (zero-allocation constant broadcast when all 2M points share one radius or group) or `Column::Array(Arc<[T]>)` (contiguous 32-byte-aligned slice with copy-on-write sharing across operator stages). Never store per-particle CPU arena handles at million scale; address collections by chunk/table. *(Supported by `blender/source/blender/blenkernel/BKE_attribute_storage.hh`, `openvdb/openvdb/openvdb/points/AttributeSet.h`, `zeno/zeno/include/zeno/types/AttrVector.h`, `nexus/src/state.rs`.)*
- **GPU storage (SoA for compute → packed AoS for render/TLAS):**
  1. *Compute/Operator stage:* One 1D `StorageBuffer` per active non-constant column (`pos[]`, `vel[]`, `rot[]`, ...), plus a small uniform block for `Single` constants. Kernels touch only the columns they read/write with coalesced 128-byte warp transactions (optionally AoSoA tile-32 for heavy physics later). *(Supported by `warp/warp/native/array.h`, `zeno/projects/CUDA/Structures.hpp`, `taichi/taichi/ir/snode.h`.)*
  2. *Render/Ray-tracing stage:* A final GPU compute pass packs only visible/alive elements into either `VkAccelerationStructureInstanceKHR` (64 B/piece) + compact `InstanceRenderData` (for solid pieces) or a 32-byte aligned `GpuPointRender` struct (`pos: vec3f, radius: f32, vel_or_color: ...`) for point drawing. *(Supported by `bevy_hanabi/src/attributes.rs`, `zeno/zeno/include/zeno/types/InstancingObject.h`.)*
- **Stable IDs:** Every point/piece has an immutable `id: u32` (or `u64` if spawning >4B over a film) assigned once at creation/scatter and **never reassigned on compaction, frustum culling, or sorting**. Deterministic noise/randomness hashes `(id, seed)` — never the volatile array index — eliminating frame-to-frame popping. *(Supported by `blender/source/blender/blenkernel/BKE_instances.hh`, `bevy_hanabi/src/render/vfx_common.wesl`, `bevy_hanabi/src/render/vfx_render.wesl`.)*
- **Groups:** Store named groups as bits in a `group: u32` (up to 32 groups, expandable to `u64` or multiple `u32` mask columns) with a `HashMap<String, u32>` name-to-bit table in the schema header. Operators test `(group[i] & mask) != 0` in one instruction with zero string storage per element. *(Supported by `openvdb/openvdb/openvdb/points/AttributeGroup.h`, `warp/warp/native/hashgrid.h`.)*

---

### 2. How operators are described, lowered to GPU code, and kept node-view-ready

**Recommendation:** Use a **two-level declarative IR** serialized as plain JSON/TOML (and constructible via a typed Rust builder): a **coarse `OperatorGraph` DAG** of geometry nodes whose per-element parameters are **fine `FieldExpr` DAGs** stored in a flat `ExprModule` arena.

- **Plain text / Rust now, node view later:**
  - The canonical file format is a flat list of `OpNode { id, op_kind, inputs: Vec<PortRef>, params, seed }` and `ExprModule { exprs: Vec<Expr> }` indexed by `ExprId(NonZeroU32)`.
  - Today, artists and AI workers author scenes via Rust builders or Python/JSON scene scripts (`rendom` CLI). Later, a visual node editor simply reads/writes the exact same `OpNode` and `ExprId` edges plus an optional ignored `ui_pos: [f32; 2]` metadata block — zero changes to the runtime or contracts. *(Supported by `bevy_hanabi/src/graph/expr.rs`, `bevy_hanabi/src/graph/node.rs`, `zeno/zeno/include/zeno/core/Graph.h`.)*
- **How each operator becomes GPU code:**
  - **Fused Field Compute Stage (noise, attract, follow SDF, easing/strikes, attribute math):** Contiguous per-element operators that do not change element count are walked in topological order and lowered into **one generated Slang/GLSL compute shader** (dead attributes stripped, `Single` constants inlined as uniforms, `#line` comments pointing back to `OpNode` IDs, compiled once and cached on disk by IR hash). *(Supported by `blender/source/blender/functions/FN_field.hh`, `blender/source/blender/functions/FN_field_evaluation.hh`, `bevy_hanabi/src/render/vfx_update.wesl`, `warp/warp/_src/codegen.py`, `khal/crates/khal/src/shader.rs`.)*
  - **Scatter:** Deterministic pre-pass (or GPU compute pass) builds a triangle-area (or SDF-surface) prefix-sum CDF, maps `id -> (tri, barycentric)` via binary search + stateless hash of `(id, seed)`, and outputs `pos`, `normal`, `rot`, `id`, `seed`. Optional Poisson-disk rejection runs via a GPU spatial hash grid. *(Supported by `blender/source/blender/nodes/geometry/nodes/node_geo_distribute_points_on_faces.cc`, `warp/warp/native/hashgrid.h`.)*
  - **Noise:** Built-in stateless 3D/4D gradient and curl noise functions in the engine shader stdlib, called directly inside the fused field compute shader (no texture lookup or CPU round-trip). *(Supported by `warp/warp/native/noise.h`.)*
  - **Attract:** Field expression inside the fused compute shader computing radial acceleration or smooth time-eased interpolation toward a target point, curve, or SDF surface (with optional shell damping to prevent overshoot). *(Supported by `bevy_hanabi/src/modifier/force.rs`, `SPlisHSPlasH/SPlisHSPlasH/AnimationField.h`.)*
  - **Follow / Collide with a Distance Field:** Both analytical film SDFs (imported directly from the film's Slang/GLSL SDF module!) and baked sparse NanoVDB SDF grids (`PNanoVDB.h` bound as a `uint32_t` storage buffer) expose one shader interface `eval_sdf(p) -> (dist, grad)`. Particles query `dist` and `grad` directly inside the fused compute shader to slide along surfaces, orbit at offset `d0`, or reflect on contact. *(Supported by `openvdb/nanovdb/nanovdb/PNanoVDB.h`, `openvdb/nanovdb/nanovdb/examples/ex_collide_level_set/nanovdb.cu`, `warp/warp/native/volume.h`, `PhysX/physx/include/PxSDFBuilder.h`.)*
  - **Fracture:** **Offline authoring operator (CPU pre-pass), never per-frame GPU booleans.** Runs once at scene-build/bake time (Voronoi/cutout slicing, generating N watertight chunk meshes normalized to local origins + a `Point` table of rest centroids/orientations/chunk `mesh_id`s + crack-wave arrival order). At render time, those chunks are ordinary instanced pieces moved on GPU. *(Supported by `PhysX/blast/include/extensions/authoring/NvBlastExtAuthoringFractureTool.h`.)*
  - **Copy to Points:** Dedicated GPU compute pass that evaluates the active selection mask, maps each selected point's `(pos, rot, scale, mesh_id)` into a packed 3×4 transform (`VkAccelerationStructureInstanceKHR`) and deduplicated BLAS prototype handle, and emits an indirect count if masked. *(Supported by `blender/source/blender/nodes/geometry/nodes/node_geo_instance_on_points.cc`, `bevy_hanabi/src/render/effect_cache.rs`.)*

---

### 3. Simulation cache layout (random-access per frame) and size per frame

**Recommendation:** Adopt **Blender Bake's split `meta/` + `blobs/` content-addressed layout** for points/pieces, plus **standalone `.nvdb` files** for sparse smoke/SDF volumes.

```text
cache/<sim_name>/
  schema.json                 # domain, static column refs, group bitmask names, BLAS mesh refs
  blobs/<xxh3_64>.bin         # 32-byte-aligned raw (or zstd-compressed) column arrays, deduplicated
  meta/frame_000000.json      # atomic per-frame manifest: count, time, bounds, col -> {blob, offset, len, codec}
  meta/frame_000001.json
  volumes/frame_000001.nvdb   # optional sparse NanoVDB grids (smoke density, velocity, baked water SDF)
```

- **Why any frame can be read alone:** A worker assigned frame `F` reads only `schema.json` + `meta/frame_F.json` (a few KB), then mmaps or preads the exact byte slices from `blobs/`. Static columns (`id`, `seed`, `mesh_id`, `scale`, `group`, fractured chunk meshes) hash identically across frames, so they are stored **once** in `blobs/` and referenced by every frame manifest. Every manifest is written via temp-file + atomic rename so crashed bakes never leave corrupt frames. *(Supported by `blender/source/blender/blenkernel/BKE_bake_items_paths.hh`, `blender/source/blender/blenkernel/BKE_bake_items_serialize.hh`, `openvdb/nanovdb/nanovdb/io/IO.h`, `zeno/zeno/include/zeno/extra/GlobalComm.h`.)*
- **Motion blur from cache:** Storing `vel` (and `ang_vel` for rigid pieces) inside each frame allows single-frame shutter motion blur without opening frame `F+1`; alternatively, linear/SLERP interpolation between `frame_F` and `frame_{F+1}` matched by stable `id` avoids storing velocities at all.
- **Size per frame (calculated for the owner's hard case):**

| Workload | Static (stored ONCE/shot) | Dynamic columns per frame | Uncompressed / frame | Compressed (byte-shuffle + zstd, typical ~1.8–2.5×) | 10 s shot (240 frames) |
|---|---|---|---|---|---|
| **100,000 moving pieces** (with `vel` + `ang_vel`) | `id` (4 B), `mesh_id` (4 B), `scale` (12 B), `seed` (4 B), `group` (4 B) = **2.8 MB once** | `pos` (12 B) + `rot` quat (16 B) + `vel` (12 B) + `ang_vel` (12 B) = **52 B/piece** | **5.20 MB** | **~2.2–3.0 MB** | **1.25 GB raw** (~0.6 GB zstd) |
| **100,000 moving pieces** (pose only, interp `F..F+1`) | 2.8 MB once | `pos` (12 B) + `rot` quat (16 B) = **28 B/piece** | **2.80 MB** | **~1.3–1.8 MB** | **0.67 GB raw** (~0.35 GB zstd) |
| **2,000,000 dust points** (full dynamic: `pos`, `vel`, `f16x4` color, `f16x2` radius/alpha) | `id` (4 B), `seed` (4 B), `birth` (4 B), `group` (4 B) = **32.0 MB once** | `pos` (12 B) + `vel` (12 B) + `color_rgba16f` (8 B) + `radius_alpha_f16` (4 B) = **36 B/point** | **72.0 MB** | **~30–42 MB** | **17.3 GB raw** (~8–10 GB zstd) |
| **2,000,000 dust points** (minimal: `pos` + `vel`, shade from static `seed` + `age`) | 32.0 MB once | `pos` (12 B) + `vel` (12 B) = **24 B/point** | **48.0 MB** | **~20–28 MB** | **11.5 GB raw** (~5–7 GB zstd) |
| **Pure `f(t)` procedural (Needs 1–3)** | Scene JSON + prototype meshes (<5 MB) | *Recomputed on GPU in <1 ms* | **0 B** | **0 B** | **0 B** |

> **Takeaway:** 100k rigid pieces are cheap to cache (~5 MB/frame), while 2M baked points eat ~50–72 MB/frame (~12–17 GB per 10 s). That strongly reinforces RENDOM's core rule: **bake only true history (Need 4); evaluate Needs 1–3 as pure functions of film time with 0 B disk cache.**

---

### 4. Pure function of film time vs. history needed (the five needs, one by one)

| Owner's Need (`docs/BRIEF.md`) | Pure `f(film_time)` or History? | Exact reasoning & boundary | Supporting references |
|---|---|---|---|
| **1. Scripted motion of 3k–1M pieces** (assemble, hang and wait, strike, dead stop, fall, swap with exact arrival time and place) | **Pure function of film time `t` (100%)** | Every stone has static `(rest_pos, rest_rot, start_pos, t_depart, t_arrive, seed)` and deterministic easing/strike/arc formulas. Both `pos(t)` and exact shutter poses `pos(t_s)` for `t_s ∈ [t0, t1]` evaluate in one stateless GPU pass in any frame order, with zero history and zero cache. | `blender/source/blender/functions/FN_field.hh`, `SPlisHSPlasH/SPlisHSPlasH/AnimationField.h` |
| **2. Points and dust in the millions** (snow, sparks, spray, embers, lit in fog, motion blur) | **Pure `f(t)` for ~80% of shots; History only for multi-bounce / fluid-advected spray** | Falling snow, ambient dust motes, embers/sparks under gravity + linear air drag (`p(t) = p0 + v0*(1 - e^{-kt})/k + ...`) + deterministic 4D curl-noise displacement around a ballistic curve are pure functions of `(id, seed, birth, t)`. **History is needed only** when particles must accumulate multi-bounce collisions off moving walls or advect through a non-analytical velocity grid. | `warp/warp/native/noise.h`, `bevy_hanabi/src/graph/expr.rs`, `openvdb/nanovdb/nanovdb/examples/ex_collide_level_set/nanovdb.cu` |
| **3. Attributes and fields** (scatter, noise, attract, follow SDF, fracture, copy to points) | **Pure `f(t)` for authoring & parametric fields; History only for ODE force integration** | Surface scatter, 3D/4D noise, parametric attractors (blending to target by `u(t)`), snapping/sliding onto an analytical or NanoVDB SDF (`p - d(p)*∇d(p)`), offline-authored fracture chunks released on a timed crack wave, and copy-to-points are all pure. **History is needed only** for stateful time-integrated forces (`v += a(p)*dt` across many substeps). | `blender/source/blender/nodes/geometry/nodes/node_geo_distribute_points_on_faces.cc`, `blender/source/blender/nodes/geometry/nodes/node_geo_instance_on_points.cc`, `PhysX/blast/include/extensions/authoring/NvBlastExtAuthoringFractureTool.h`, `openvdb/nanovdb/nanovdb/PNanoVDB.h` |
| **4. Real simulation with history** (colliding/piling rigid pieces, water splash, smoke) | **History required → Bake once, then read purely per frame** | Contact piling, SPH/MPM liquid splashes, and Eulerian smoke depend on prior substeps. Run an explicit offline deterministic **Bake** stage (fixed substep `dt`, deterministic hashing/atomics) into the Q3 `meta/`+`blobs/`+`.nvdb` cache. Once baked, rendering frame `F` is again a pure random-access read. | `rapier/crates/rapier3d/Cargo.toml`, `nexus/crates/nexus3d/tests/determinism.rs`, `warp/warp/native/deterministic.h`, `salva/src/geometry/hgrid.rs`, `blender/source/blender/blenkernel/BKE_bake_items_serialize.hh` |
| **5. Pieces in hardware ray structure + distance field world together** (same shadows, reflections, fog) | **Pure per-frame (and per-shutter-sample) build/refit** | Whether piece transforms came from pure `f(t)` or a baked cache, the GPU packs transforms into `VkAccelerationStructureInstanceKHR` and builds/refits the TLAS fresh for frame `F` (no cross-frame GPU history). Rays trace `t_hit = min(t_sdf, t_tlas)` so pieces and SDFs share shadows, dark-water reflections, and volumetric fog automatically. *(Memory & rebuild-time limits for 100k pieces are measured by the GPU probe task; raw instance buffer for 100k pieces is only 6.4 MB.)* | `warp/warp/native/bvh.h`, `zeno/zeno/include/zeno/types/InstancingObject.h`, `PhysX/flow/include/nvflowext/shaders/NvFlowRayMarch.hlsli` |

---

### 5. Drawing, lighting, and motion-blurring millions of points without flicker — and when order matters

- **Anti-flicker rendering (no 1-pixel strobing):**
  - Never rasterize raw 1-pixel `POINT_LIST` primitives: sub-pixel particles pop between pixels and cause severe temporal shimmer.
  - Render points as **camera-facing soft-Gaussian quads** (instanced via indirect draw, `bevy_hanabi/src/render/vfx_render.wesl`, `bevy_hanabi/src/render/effect_cache.rs`) with a **minimum screen-space radius clamp** (`r_px = max(r_projected, 0.85 px)`) and **energy-conserving opacity scaling** (`alpha_eff = alpha * (r_projected / r_px)^2`). Sub-pixel dust dims smoothly rather than blinking on and off.
  - For **motion blur**, we have two clean modes (matching `docs/BRIEF.md`'s switchable per-shot blur):
    1. *Exact multi-sample shutter blur (offline final):* Because RENDOM already accumulates `N` samples per pixel across shutter time `t_s ∈ [t0, t1]` (`docs/references.md`), evaluate `pos(t_s)` (from pure `f(t_s)` or `pos + vel * (t_s - t_center)`) per sample batch — producing exact curved motion blur, DoF, and reflections with zero artifacts.
    2. *Fast velocity-stretched capsules (preview or 2M dust in one pass):* Stretch each billboard along screen-space `p(t1) - p(t0)` into an oriented capsule and divide brightness/opacity by `(1 + streak_len / (2 * r_px))` to conserve energy.
- **Unified lighting and fog:**
  - Shade each particle using the **exact same scene lighting & fog functions** as the raymarched world: evaluate shadow visibility (short ray query against TLAS + SDF toward key light(s)), Henyey-Greenstein phase function for dust illuminated inside light beams, soft depth fade against primary scene depth `t_scene` so sprites do not hard-clip walls, and analytical/marched fog transmittance `exp(-σ_t * t_cam)` from camera to particle. *(Supported by `PhysX/flow/include/nvflowext/shaders/NvFlowRayMarch.hlsli`, `openvdb/nanovdb/nanovdb/math/HDDA.h`.)*
- **When does order matter?**
  - **Order does NOT matter (skip sorting!)** for:
    1. *Additive emissive particles* (sparks, embers, backlit glowing dust in beams): `RGBA32F` additive blending is commutative; evaluate in stable `id` order for bit-reproducible accumulation.
    2. *Opaque solid specks* (small stone chips, dense debris): standard depth test (`Z-buffer`) is exact without sorting.
    3. *Offline multi-sample stochastic transparency:* At 64–256 SPP, each sample stochastically keeps or discards a translucent dust mote using a stateless hash of `(pixel, sample_index, stable_id)` compared against `alpha_eff`. This is **100% order-independent**, handles overlapping dust/smoke/DoF cleanly, and avoids sorting 2M points altogether.
  - **Order DOES matter (GPU sort required)** only for:
    - *Low-SPP preview or single-pass alpha-blended (`src_alpha, 1 - src_alpha`) dark soot/smoke/mist sprites* where front-to-back or back-to-front order changes final color. When needed, frustum-cull first, then run a dynamic GPU radix/merge sort on a **64-bit tie-broken key `(depth_u32 << 32) | stable_id`** so equidistant particles never swap order and flicker between frames. *(Do NOT copy `bevy_hanabi/src/render/sort.rs`'s fixed 3 MB / 131k-particle buffer cap; size the sort buffer to visible particle count.)*

---

### 6. What we take, what we leave, and what waits

| Horizon | Take / Build | Leave out |
|---|---|---|
| **Now (Contracts + Tower Proof)** | • Columnar SoA `AttributeTable` + `InstanceTable` (`Point`, `Instance`, `Detail`, `Single` broadcast, `u32` stable `id`, `u32` bitmask `group`, `Static`/`Dynamic` flags)<br>• Serializable `OperatorGraph` + arena `ExprModule` IR lowered to fused Slang/GLSL compute shaders with `#line` diagnostics<br>• Pure `f(t)` GPU evaluation + `CopyToPoints` → `VkAccelerationStructureInstanceKHR` packer<br>• Stateless hash-seeded 3D/4D noise + analytical SDF queries inside compute<br>• Soft energy-conserving particle billboards (additive / depth-tested / stochastic transparency) | • All code from **ideas only** repos (`zeno`, `blender`, `wgsparkl`)<br>• Bevy ECS / real-time 16 ms spawner loops<br>• Python/CUDA JIT runtimes (`warp`, `taichi`, `newton`) as core engine deps<br>• Rust-GPU nightly shader builds (`nexus`, `khal`)<br>• Fixed 131k-particle sort buffers |
| **Phase 2 (First simulation / volume shots)** | • Frame-independent `meta/` + content-addressed `blobs/` cache (Blender Bake design)<br>• `PNanoVDB.h` + `.nvdb` sparse SDF/smoke reader & HDDA raymarching<br>• Offline CPU Voronoi fracture authoring tool (Blast-style chunk meshes + rest poses)<br>• Deterministic GPU scatter-sort-reduce (`warp` pattern) & tie-broken radix sort when alpha-blended low-SPP preview needs it | • Per-frame GPU boolean mesh fracturing<br>• CPU-only OpenVDB `PointDataGrid` dynamic tree rebuilds |
| **Wait (Explicitly deferred)** | • Visual node editor GUI (fits cleanly later over our serialized `OperatorGraph`)<br>• Choosing and integrating a physics solver for Need 4 (`rapier` CPU RBD vs `nexus`/`PhysX` GPU RBD/MPM vs SPH)<br>• Live interactive fluid/smoke solvers | — |

---

## Worked Example: The Flying Stones of the Tower (One-Page Contract Sketch)

This shows how the recommended attribute and operator contracts express our first proof (`docs/BRIEF.md`: 3,000 flying stones building a castle tower, scaling unchanged to 100,000 stones + 2,000,000 dust motes) as a **pure function of film time `t`**, with **zero simulation cache on disk**.

### 1. Schema: `tower_stones` (`Instance` domain, N = 3,000 .. 100,000)

- **Prototype BLAS Table (4–16 low-poly stone variants, static):** `protos = ["stone_a", "stone_b", "stone_c", "arch_key"]`
- **Group Bitmask Table:** `BIT_0 = "base_ring"`, `BIT_1 = "wall"`, `BIT_2 = "battlement"`, `BIT_3 = "hero_strike"`
- **Static columns (authored once on CPU, uploaded once to GPU):**
  - `id: u32`, `seed: u32` — immutable stone identity & RNG salt
  - `mesh_id: u32` — index into prototype BLAS table
  - `group: u32` — bitmask of tower zones
  - `rest_pos: vec3f`, `rest_rot: quat`, `scale: vec3f` — exact final masonry pose in the finished tower
  - `start_pos: vec3f` — initial hover/scatter position above the black lake
  - `t_depart: f32`, `t_arrive: f32` — exact beat-locked launch and dead-stop arrival times (seconds)
- **Dynamic columns (recomputed on GPU at any shutter sample time `t_s`, never cached):**
  - `pos: vec3f`, `rot: quat`, `settled: u32` (0 = flying, 1 = locked dead-stop)
- **GPU memory:** Static = `76 B × N` (**228 KB** at 3k stones; **7.6 MB** at 100k). Dynamic + packed `VkAccelerationStructureInstanceKHR` (64 B) = `96 B × N` (**288 KB** at 3k; **9.6 MB** at 100k).

### 2. Operator Graph (plain JSON / Rust IR; renders identically in a future node UI)

```text
[1] TowerMasonryLayout (CPU, static)
      out: tower_stones (Static columns: id, seed, mesh_id, group, rest_pos, rest_rot, scale)
        │
[2] AssignFlightSchedule (CPU or GPU static pre-pass; pure FieldExpr)
      in:  tower_stones
      expr: t_arrive = beat_grid(rest_pos.y, group, hash(id, seed))
            t_depart = t_arrive - lerp(0.55, 0.90, hash01(id, seed))
            start_pos = rest_pos + radial_out(rest_pos) * 18.0 + vec3(0, -6.0, 0)
        │
[3] EvalStoneFlight (GPU fused compute shader; pure function of film time `t_s`)
      in:  tower_stones, film_time = t_s, scene_sdf (rock + lake SDF module)
      expr:
        u       = clamp((t_s - t_depart) / (t_arrive - t_depart), 0.0, 1.0)
        e       = ease_in_quart_dead_stop(u)                     # accelerates hard, stops dead at u = 1
        arc_p   = mix(start_pos, rest_pos, e) + vec3(0, sin(PI * e) * 3.5, 0)
        turb    = curl_noise3(arc_p * 0.25, t_s * 0.5, seed) * sin(PI * u) * 0.6
        p_raw   = arc_p + turb
        d, grad = eval_scene_sdf(p_raw)                          # raymarching & pieces share one SDF!
        pos     = p_raw + grad * max(0.0, 0.35 - d) * (1.0 - e)  # deflect above rock/water during flight
        rot     = slerp(spin_quat(seed, t_s - t_arrive), rest_rot, e)
        settled = u32(u >= 1.0)
        │
        ├──▶ [4] CopyToInstances (GPU compute)
        │          packs (pos, rot, scale, mesh_id, id) -> VkAccelerationStructureInstanceKHR[]
        │          -> TLAS build/refit -> unified ray query + SDF marcher (shadows, water reflections, fog)
        │
        └──▶ [5] ImpactDustField (GPU fused compute; pure function of `t_s - t_arrive`, M = 2,000,000 points)
                   each dust point k belongs to stone parent_id = k % N with static (seed_k, dir_k, speed_k)
                   age = t_s - t_arrive[parent_id]               # negative before strike -> culled (alive = 0)
                   pos = rest_pos[parent_id] + ballistic_drag(dir_k * speed_k, age, gravity, drag)
                         + curl_noise3(...) * smoothstep(0.0, 0.4, age)
                   -> compact alive points -> soft energy-conserving billboards lit by tower windows & fog
```

### 3. Why this satisfies every requirement
- **Random-access determinism:** Rendering frame 72 (`t = 3.000 s`) alone on a fresh process executes `[3] → [4] → [5]` for each shutter sample `t_s ∈ [2.979, 3.021]` in ~1–3 ms on an RTX 4090 — no prior frames, no disk cache, bit-identical across workers.
- **Exact strikes & motion blur:** At `u < 1.0`, `pos(t_s)` sweeps across the shutter giving physical blur; at `t_s >= t_arrive`, `e = 1.0` locks `pos = rest_pos` with zero residual drift (true dead stop).
- **Drop-in path to Need 4:** If a later shot collapses the tower into a colliding rubble pile, only node `[3]` is swapped from `EvalStoneFlight(t_s)` to `ReadBakeCache("tower_collapse", t_s)`; nodes `[1]`, `[4]`, `[5]`, and the renderer stay untouched.
