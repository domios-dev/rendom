## How to write a backend

The platform selects the implementation behind `rendom_gpu::Device` at
compile time. A Metal device exports the same neutral `Device`, `Buffer`,
`Image`, `Kernel`, shape and instance types. It provides the same opening
and capability probe, resource creation and upload, shader and pipeline
creation, scene builds, queue completion, readback and presentation operations.
Scene preparation uses those public names without a backend type parameter.
An implementation can use native representations behind them. Each command
is dispatched statically.

The graph runner uses a statically selected `Backend` and its `GraphBackend`
companion for allocation compatibility, query capacity, completion and timestamp
units. Graphs carry imported handles and slots resolved when their passes are
declared. The runner issues explicit waits from those declarations across
command lists, frames and temporary-allocation reuse. Vulkan also tracks image
layouts and resource uses shared with work outside the graph.

Provide conversions from every public resource handle to the backend's
`Raw`. All handles for one allocation must report the same identity while
any of them can still be used. `build_inputs` exposes the buffers and shapes a
build reads, and `trace_inputs` exposes a scene's child shapes to every shader
pass that binds the scene. The native program layout owns the resolved slots.
Publish host writes before the next device read, including any required
cache flush. Coordinate imports used by another runner or by work outside
the graph through backend tracking or explicit completion and ownership
transfer. A runner's history covers only the work it records.

An update wait makes old contents visible for reading and orders the write.
Use it for shader atomics, loaded attachments and mesh refits. A refit also
waits for readers of the mesh reached through any scene.

Run `cargo test -p rendom-render --test backend_replay` on the reference card.
It prepares a Fast frame through the normal renderer and runs the same pass
list on the fake. A second submission overwrites an imported buffer. Removing
its read declaration makes the fake reject the overwrite.
The `a_crowded_then_occluded_fast_frame_replays_on_one_queue` test in
`fast_hidden` also replays two consecutive frames on the same runner, with the
only copy cell visible first and rejected in the second frame.
The fake checks resource hazards and command ranges. It does not execute
shaders, so an uninitialised counter within a shader buffer or an out-of-range
index emitted into a compacted list needs a native shader test.

### Port order for Metal

1. Port the Windows-specific Slang runtime loader and shim. Start with
   `crates/rendom-shader/src/slang.rs` and `crates/rendom-shader/src/shim.cpp`.
   Confirm compiler loading, compilation and diagnostic propagation on macOS.
2. Add target-specific blobs, reflection, hidden metadata side-table bindings
   and shader passes. Select the device target in
   `crates/rendom-render/src/shaders.rs` and `crates/rendom-render/src/pack_out.rs`.
   Verify layouts with the write-and-readback probes below.
3. Implement native handles, allocation, encoders, completion and the window
   interface. Run the shared frame sequence against the new backend.
4. Run the production headless graph and the Air witnesses below. Compare
   shadow visibility, moving instances, cut-out leaves and final pictures
   against the Vulkan reference.

### Shared command contract

Start with `crates/rendom-gpu/src/backend.rs` and the shared sequence in
`crates/rendom-gpu/examples/seam/frame.rs`. Implement `Backend` with opaque,
device-owned handles and `Screen` on the window thread. Run
`cargo test -p rendom-gpu --lib backend::tests` from the checkout. The fake runs
the sequence without a card and checks resource kinds, initialized ranges, waits,
tickets and window loans. Run `cargo run -p rendom-gpu --example seam` with
`RENDOM_VALIDATION=1` on the Vulkan reference. Add `-- --show` for direct
presentation, dropped loans and resize. Use the same sequence for the next backend.

1. Choose a shader target, declare its actual abilities, and implement resource
   creation. The target owns the physical layout of instances, constants and
   shader arguments. Use `ImageDesc::usage()` and allocate instance storage
   separately from ordinary buffers. Two allocations with the same byte count
   can have different requirements. Use one ordered shape table for allocation,
   instance placement and scene building. Retain the table, its child shapes
   and resources accessed through shader arguments until the last ticket using
   them completes. Allocate a packed destination from the size reported for that
   source build after the query ticket completes.
2. Compile for the chosen target. Reflect each entry point and resolve its
   argument names to slots before recording its work. Keep those slots with the
   program layout. Bind constants using the target's layout and lower each
   reflected resource according to its kind. Use `RENDOM_PUSH_CONSTANT` in
   engine Slang. Key caches on the compiler version, target, layouts, target
   prelude, source dependencies and ordered pass versions. The compiler and
   cache support Vulkan binaries and offline Metal text with reflection.
   A drawing target needs a native program plus equivalents for the current infinity, unset-static
   and table passes, or evidence that its compiler already preserves their results.
3. Encode in order. A dependent use waits for the last writer. A new writer also
   waits for intervening readers, including readers in earlier submissions.
   Publish tracked layouts and new tickets only after a successful submit.
   `done()` is a nonblocking completed prefix even if a later command buffer
   finishes early. Keep answers with submitted work. Reading a finished buffer
   works after the receipt is dropped. A window lends an image at most once at
   a time and shows it after a ticket covering the source write.

D3D12 places the engine's constant bytes in root constants or a constant
buffer according to the root signature and its budget. Translate waits to
transitions and ordering barriers. Choose resource flags when allocating.
Translate indirect commands to signatures and `ExecuteIndirect`. Preserve the
nonzero workgroup origin of a sliced dispatch through target shader lowering,
since Dispatch has no base-group argument. The built
scene consumes the DXR instance format, with the address patched inside the
backend. [Resource flags](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_resource_flags) and [DXR instance descriptors](https://learn.microsoft.com/en-us/windows/desktop/api/d3d12/ns-d3d12-d3d12_raytracing_instance_desc).

Metal switches encoder kinds as work changes between blit, compute, render and
acceleration builds. Use fences for untracked hazards between encoders and
keep a completed prefix over any internal queues. Make indirect resources
resident for their passes, including shapes referenced by a scene and resources
inside argument buffers. Use a loop or indirect command buffer for a batch of
draws. Preserve the sliced dispatch origin in the target shaders. Check whether
timestamps, memory budget and queue priority provide the
same observables before using them to pace work. Keep drawable ownership on the
window thread. [Argument buffer residency](https://developer.apple.com/documentation/metal/tracking-the-resource-residency-of-argument-buffers) and [compute passes](https://developer.apple.com/documentation/metal/compute-passes).

### One Fast frame on the MacBook Air

Pin the engine commit, fixture, camera, sample time, seed, resolution, quality
and Slang release. The current pin is `slang-2026.24.2` in the shader build
script. Draw headless. Keep the two scenes of the shared sequence as a small
check on shape ordering, then use a fixed real Fast frame with a moving skinned
body and a MASK leaf whose holes have a visible receiver behind them.

- **Record layout.** The reference consumes 64 bytes per instance. The first
  48 are the 3×4 row-major transform, then row ID and mask at byte 48
  (24/8 bits), object and flags at byte 52 (24/8 bits), and the backend's
  shape address at byte 56. This is the output of the reference target's
  `place_instance`; engine code never writes the address. On the Air use
  the SDK's user-ID descriptor with the packed 4×3 transform in column order
  at bytes 0–47, then 32-bit options, mask, intersection table offset,
  acceleration-structure index and user ID at offsets 48, 52, 56, 60 and
  64. Use a 68-byte stride if the SDK's `sizeof` and `offsetof` agree.
  Check those values with a native probe before emitting descriptors. Carry
  RENDOM's object metadata in a side table addressed by the corresponding
  instance ordinal, exposed through the target's hit accessors. Use the user
  ID for the row ID. Keep the intersection table offset available for the API. Translate opacity to native option bits.
  Reserve an inert mask-zero entry for an absent shape. Check two instances
  with different transforms, IDs and shapes so an index swap is observable.
  [User-ID instance descriptor](https://developer.apple.com/documentation/metal/mtlaccelerationstructureuseridinstancedescriptor).
- **Bindings and refit.** The caller provides vertex and index streams, the
  ordered shape list and logical slots. The backend allocates and binds the
  native instance buffer, resolves each shape-table entry, and binds the
  ordered child structures to the scene descriptor. The placement shader binds the
  instance output, shape table and placement parameters, and writes transforms,
  masks, IDs and opacity through `place_instance`. Bind the built scenes as
  `landed` and `flying` for the shadow stage with the plane and cutout data.
  Run the existing skin shader, wait for its corner writes, and refit
  the mesh built with update support and the same index data and geometry
  ordering. Wait for refit before building the placed scene and for the
  scene build before the visibility query. Compare a position hit before
  the motion, a position hit after the motion, and the post-refit result
  against a full rebuild at the second pose.
- **Leaf and shadow.** Keep opaque triangles first and candidate triangles
  second in the same index stream. Use their geometry identity and
  primitive-local index to find the original triangle, interpolate UVs with
  the candidate barycentrics, and call the real `cutThereRay` from
  `fast_cuts.slang`. Select the exact cutout mode. Commit a triangle only
  if that predicate says it blocks. A ray through a known hole must reach the
  receiver or miss, according to the fixture. The paired solid-leaf ray must
  be blocked. On both machines use the real `traceShadow` from
  `fast_shadows.slang` to emit a 0/1 visibility value for each of the same
  10,000 stored rays. Record their inputs and first differing ray.
- **Acceptance.** Require identical visibility bits for all 10,000 rays,
  including the hole/solid and moving-body witnesses, and exact IDs on the
  witnesses. Compare same-size final sRGB PNGs with `rendom compare` and
  a per-channel diff. The Air proof allows one 8-bit code
  value in any RGB channel at any pixel, with alpha exact. The same-card
  seam check is zero changed pixels. Keep timings and memory separately
  from parity, and report the first named failing step with its smallest
  reproducible input.

### What we know about Fast on Metal

Only Slang has read these shaders. Apple’s Metal compiler and device were not used.

In the initial Windows preflight, pinned Slang 2026.24.2 emitted MSL for 433 of 445
requests in 130.6 seconds with an empty shader cache. The fixtures cover a
skinned person, MASK leaves, copies, clustered geometry, mirrors, old water,
volumetric air, a clear screen, a baked room, a film surface and dust. The pool
shader was absent from the source revision. Run
`cargo run -p rendom-render --example metal_list -- OUTPUT SCENE.json …`
on the Vulkan reference to regenerate the inventory. It records the actual
Fast requests for one small frame per fixture and compiles each Metal variant
uncached. Save the inventory inside the parcel and run
`cargo run -p rendom-render --example metal_list -- --rays PARCEL/rays`
to record the Vulkan ray answers, geometry and shader text. Render the
fixed Vulkan frame with `rendom frame --quality fast` and include the scene,
clock, referenced assets and picture. Record the engine commit, Slang
release, frame and settings, then hash the parcel files into one SHA-256 manifest.

Two Slang faults accounted for the initial 12 refusals.

- Cluster vertex entry `vs_mesh_lod` in `raster.slang`, MODE 4.
  `SV_DrawIndex` gave E40006. Each single-instance command carries its
  metadata index in `first_instance`. The vertex entry reads
  `SV_StartInstanceLocation`, which Slang emits as Metal `[[base_instance]]`.
- Dust’s geometry shadow compute entry in `geometry/shadow.slang`.
  `CandidateInstanceContributionToHitGroupIndex` gave E36107. Metal looks
  up the candidate or committed instance ordinal in the queried scene’s
  object table. Bind the tables written by the placement pass as
  `flying_instance_objects`, `landed_instance_objects` and
  `unlit_instance_objects`. Vulkan reads its instance contribution field.

The inventory counts distinct MSL argument indices and records the highest
buffer index. A gap can put the highest index past 30 even when the count is
31 or lower. The preflight found these overflowing signatures.

| Entry and fixture | Buffers used | Highest index |
|---|---:|---:|
| `shade`, MASK leaves, primary and edge | 36 / 35 | 41 / 40 |
| `shade`, copies, primary and edge | 38 / 37 | 43 / 42 |
| `shade`, clusters, primary and edge | 30 / 29 | 35 / 34 |
| `shade`, mirror fixture, primary and edge | 31 / 30 | 36 / 35 |
| `mirror`, sharp mirror | 51 | 51 |
| `shade`, old water, primary and edge | 43 / 42 | 48 / 47 |
| `shade`, clear screen, primary and edge | 33 / 32 | 34 / 33 |
| `bounce_columns`, baked room | 31 | 32 |
| `shade`, film surface, primary and edge | 30 / 29 | 35 / 34 |

Use Metal argument buffers to bring each function’s highest direct index
within 0–30. Allocate and bind from the emitted layout, and declare the
residency of the argument buffer’s resources for the pass. A six-buffer
`ParameterBlock` reduces clear-screen primary shade from 33 buffers with
highest index 34 to 28 with highest index 29. The edge variant drops from
32 at index 33 to 27 at index 28. The same change leaves old-water primary
shade at 38 buffers with highest index 43. The Mac must verify argument
buffer encoding, resource residency and the larger bundles.

Slang emits both signed infinities as divisions by zero. Request safe math
and precise FP32 functions in the Apple compiler, then check the signed
results in a readback. On an older SDK use `fastMathEnabled = false`.
[Metal math mode](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode).
Metal enables Slang’s zero initialization for variables, including locals and
arrays. A text test checks the assignment before an unset static can be read.
An indexed 1 KiB table appears
in global MSL `constant` storage, with no array materialized per thread in
the emitted function.

The Windows reflection exposes layout differences even where both targets
emit code. For example, `LookFrame.eye` is a 12-byte vector in Vulkan’s scalar
layout and a 16-byte vector in Metal constant storage, shifting `lens` from
byte 12 to byte 16. The Rust instance witness asserts a stride of 68 and
the six documented offsets at compile time. Slang reports those same
offsets for the MSL storage buffer. The native SDK descriptor and the
side-table bindings still need the Mac probes above.

| Observable | Existing use | First Metal equivalent and scope |
|---|---|---|
| Draw number | `fast/raster.slang` indexes cluster metadata through the base instance of each command. Hidden culling changes only `instance_count`. | Preserve each indirect command’s `first_instance` in the Metal encoder. |
| Multi-draw and card results | `fast/surfaces.rs:1530` submits a CPU-known cluster command count. Hidden culling edits individual indirect records on the card. | Keep command order and run the fixed range in a loop first. An ICB can use a GPU-written execution range for a later compacted batch. Backend encoder plus culling output if compacted. [Metal render ICB range](https://developer.apple.com/documentation/metal/mtlrendercommandencoder/executecommandsinbuffer%28_%3Aindirectbuffer%3Aoffset%3A%29) |
| First group of a sliced dispatch | The graph runner chooses each slice. `commands.rs:1155` forwards `from` to `cmd_dispatch_base`. | Supply the group origin separately and add it to group IDs, and origin times group size to global IDs. Backend binding plus target shader lowering for sliced entries. |
| Low queue priority | `device.rs:514` maps `Speed::Gentle` to Vulkan global priority LOW. | Meter submissions in the graph and use small command buffers. Backend queue and pacing work. [Metal command queue descriptor](https://developer.apple.com/documentation/metal/mtlcommandqueuedescriptor) |
| Timestamps | `commands.rs:587` writes query stamps. The graph runner learns slice costs from them. | Probe counter sampling and use pass boundary samples where supported. Fall back to whole-command-buffer timings for pacing. Backend counters and graph capability selection. [Metal counter sampling](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/samplecounters%28samplebuffer%3Asampleindex%3Abarrier%3A%29) |
| Memory budget | `Device::memory_use` uses Vulkan heap usage and budget. | Read `currentAllocatedSize` and `recommendedMaxWorkingSetSize`. Treat the latter as a soft device recommendation. Backend reporting and its residency thresholds. [Metal working set](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize) |
