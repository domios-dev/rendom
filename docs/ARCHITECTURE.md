# Architecture of RENDOM

Crate boundaries, data contracts, pass borders and tolerances. The code types are authoritative; this document explains them. `rendom-core`, `tests/fixtures/` and this file change only by proposal, never silently.

## 1. The crates

Dependencies point strictly downwards. `rendom-core/tests/borders.rs` verifies every `Cargo.toml` against this list (`[dev-dependencies]` may use more):

```text dependencies
rendom-core:
rendom-speaker: rendom-core
rendom-image:
rendom-files:
rendom-jobs: rendom-files
rendom-store: rendom-files
rendom-shader:
rendom-shading: rendom-core
rendom-kit: rendom-core rendom-shading
rendom-form: rendom-core
rendom-gpu: rendom-shader
rendom-graph: rendom-gpu rendom-shader
rendom-output: rendom-files rendom-image
rendom-check: rendom-image rendom-output
rendom-clock: rendom-core rendom-files
rendom-cache: rendom-core rendom-files
rendom-motion: rendom-core rendom-gpu rendom-shader rendom-graph
rendom-scene: rendom-core rendom-kit rendom-motion
rendom-layout: rendom-core rendom-scene
rendom-sheet: rendom-core rendom-image rendom-output
rendom-parts: rendom-core rendom-files rendom-scene rendom-layout
rendom-letters: rendom-core rendom-files rendom-image
rendom-mesh: rendom-core
rendom-solid: rendom-core rendom-mesh rendom-scene
rendom-sound: rendom-core rendom-scene rendom-solid
rendom-water: rendom-core rendom-scene rendom-solid
rendom-act: rendom-cache rendom-core rendom-mesh rendom-motion rendom-scene rendom-solid rendom-water
rendom-model: rendom-core rendom-files rendom-form rendom-mesh
rendom-brush: rendom-core rendom-files rendom-image rendom-mesh rendom-model
rendom-geometry: rendom-core rendom-gpu rendom-shader rendom-graph rendom-shading rendom-kit rendom-mesh rendom-water
rendom-look: rendom-core rendom-motion rendom-scene rendom-mesh rendom-gpu rendom-shader rendom-graph rendom-shading
rendom-script: rendom-core rendom-layout rendom-act rendom-look rendom-scene rendom-store
rendom-dust: rendom-core rendom-gpu rendom-shader rendom-graph
rendom-sim: rendom-core rendom-scene rendom-motion rendom-cache rendom-gpu rendom-shader rendom-graph
rendom-render: rendom-core rendom-kit rendom-scene rendom-motion rendom-cache rendom-sim rendom-geometry rendom-letters rendom-mesh rendom-look rendom-dust rendom-gpu rendom-shader rendom-graph rendom-image rendom-output rendom-water
rendom-paint: rendom-core rendom-files rendom-image rendom-mesh rendom-output rendom-scene rendom-shading
rendom-cli: rendom-core rendom-script rendom-act rendom-sound rendom-speaker rendom-files rendom-form rendom-model rendom-brush rendom-paint rendom-scene rendom-motion rendom-cache rendom-sim rendom-solid rendom-water rendom-layout rendom-parts rendom-kit rendom-letters rendom-mesh rendom-clock rendom-store rendom-sheet rendom-render rendom-gpu rendom-shader rendom-shading rendom-look rendom-graph rendom-image rendom-output rendom-check rendom-jobs
```

| Crate | Owns | Does not own | Error prefixes |
|---|---|---|---|
| `core` | shared types (`Name`, `Tick`, `FilmTime`, `Table`, `PieceRest`, `PieceNow`, `Ray`, `Hit`, `Knob`, `Error`) and matching `slang/` | behaviour | `name.` `clock.` `attribute.` `digest.` `knob.` |
| `files` | patient atomic file replacement (`replace`) | everything else | — |
| `motion` | operators, DAG `Graph`, CPU `pieces_at`, GPU `card::Mover` (feature `gpu`), `copy_to_points` | ray structures, drawing | `operator.` |
| `scene` | plain `Scene`, `FrameState`, `state_at` | relations, revisions, quality | `scene.` |
| `cache` | bake file format (`Header`, `Reader`, `Writer`) | simulation | `cache.` |
| `sim` | bake plan, CPU solver (feature `solver`), store validation (`open`, `Baked`, `Distances`) | drawing | `bake.` `cache.` |
| `geometry` | ray structures, marching, hits, data layers | motion, lighting | `geometry.` |
| `look` | light, fog, water, sampling plan, post-processing | material definitions (`shading`) | `look.` |
| `dust` | point splatting | point motion | `dust.` |
| `render` | frame pass wiring, readback, `Quality`, `FrameInputs` identity | files, job queue | `quality.` `render.` |
| `layout` | relations, solver, size classes, scene checks, probe, camera by intent | plain scene types | `size.` `place.` `block.` `scale.` `camera.` `probe.` |
| `clock` | `clock.json` lines, words, strikes, retakes, SRT -> `FilmTime` | `Tick` | `clock.` |
| `kit` | named distance-field shapes (GPU + CPU) and parameters | looks, tracing | `shape.` `knob.` |
| `form` | distance field -> sharp-edged `.glb` mesh with measured error | field evaluation, rendering | `form.` |
| `parts` | parts, repeats, stale-table checks, unfolding to plain objects | layout solver | `part.` `table.` |
| `letters` | fonts/text -> distance layer, paths, points, framing & contrast checks | tracing | `letters.` |
| `mesh` | glTF/glb loading into engine axes, alpha-cut classification, digest | tracing, look assignment | `mesh.` |
| `solid` | rigid scene surfaces under a point, along a segment and in the path of a capsule | simulation, drawing | `solid.` |
| `act` | ordered acts, step-by-step motion and immutable performance rows | drawing, script execution | `act.` `perform.` |
| `model` | Static model simplification, UV charts, texture baking and projection | distance fields, scene rendering | `model.` |
| `brush` | CPU brushes, stamps, watercolour washes, layers, semantic model painting, `tile/1` | GPU rendering, shot camera projection | `brush.` |
| `paint` | paint over a shot: capture, edge alignment, taking light out, projection onto surfaces | brushes, tracing | `paint.` |
| `store` | JSON revisions, undo, dry run, variants, `SceneHook` | scene semantics | `scene.` `store.` `variant.` |
| `sheet` | contact, strike, scale and variant sheets, image comparison, `clip.json` | rendering | `sheet.` `compare.` |
| `cli` | CLI parsing, JSON envelopes, command dispatch | computation | `cli.` |

- **Standalone binary:** `rendom-shader/build.rs` embeds all engine Slang files as `<rendom>/<crate>/<file>.slang` (used in search paths, errors and caches). `RENDOM_SHADERS=<tree>` reads from disk instead without rebuilding; identities are unchanged and `rendom doctor` reports `engine_shaders`. New `slang/` directories must be added to `build.rs`. `rendom-cli/tests/alone.rs` fails if any source-tree path leaks into the binary.
- **Slang runtime:** `slang-2026.24.2/bin/slang-compiler.dll` and `slang-glslang.dll`, searched in `RENDOM_TOOLS`, beside the executable, then build location. `py tools/pack.py <dir>` builds a self-contained folder and prints sizes and licences.
- **Unset shader statics:** `rendom-shader/src/statics.rs` traces CFG paths in compiled SPIR-V and zero-initializes non-array `static`s that may be read before write (HLSL promise; Slang otherwise leaves stale register contents). Arrays (and structs containing one) are not zeroed (slow) and emit `shader.unset_static` when reachable unread. Unmodified shaders stay identical; `Shader::hash` hashes rewritten SPIR-V.
- **Large constant tables:** `rendom-shader/src/tables.rs` extracts indexed `static const` 32-bit arrays >= 1,024 bytes into a `Shader::tables` buffer bound automatically (included in `Shader::hash`). Trap: leaving 42 kB of constants inline caused >100x slowdown and GPU TDR. Shaders without such tables are unchanged.
- **GPU-free tests:** `core`, `motion` (without feature `gpu`), `scene`, `cache`, `layout`, `clock`, `store` and `sheet` require neither GPU nor Slang.
- `rendom-scene` never depends on `rendom-render` (cannot know render quality).
- One Vulkan `Device` per process; **no global lock restricts the GPU to one process.**
- Scene preparation uses the compile-time platform implementation of `rendom_gpu::Device` and the same public buffer, image and kernel names on each platform. The backend supplies that interface without per-command dynamic dispatch.
- The production graph runner records through a statically selected `Backend`. `GraphBackend` supplies allocation compatibility, lifetime, completion and timing. Pass declarations resolve slots and describe the accesses that drive explicit waits across lists, allocation reuse and frames. The fake checks those waits using the pass list from a production Fast frame.
- [How to write a backend](backend-guide.md) gives the port order, command contract and Air parity checks.

## 2. Conventions

- **Space:** metres, right-handed (X x Y = Z), Z up, X right, camera looks toward +Y, "front" is -Y.
- **Turns:** unit quaternion `[x, y, z, w]` (local -> world, counterclockwise from axis tip). Scene `yaw` is degrees around Z.
- **Size:** always full `[width, depth, height]`, never half-extents.
- **Colour:** linear Rec.709 everywhere until the tone curve; PNG writes sRGB, video writes BT.709.
- **Light:** a white matte surface facing a light of value 1 reads 1. Light colour is irradiance at the hit after falloff. `light.key` `direction` points **toward** the light.
- **Picture:** x in `[0, 1]` left->right, y in `[0, 1]` top->bottom. `Camera::direction`, `Camera::screen` and `Camera::frame` are the sole definitions. `shift` slides in fractions of picture height without tilting verticals.
- **Memory layout:** 4-byte words in 16-byte groups; Rust `repr(C)`, Slang scalar and std430 agree. `rendom-core/tests/layout.rs` enforces field offsets and sizes against stored numbers and Slang source.

**Tolerances** (up to 250 m from world origin):

| Comparison | Limit |
|---|---|
| Piece place, pattern point, hit: GPU vs CPU | <= 0.25 mm |
| Distance-field hit | <= 1 mm |
| Turn | <= 0.0001 rad |
| At rest: place, turn, size | bit-identical |
| Repeat frame (same shader binary, driver, GPU) | bit-identical |
| Reference pictures | small threshold in `rendom-check` (driver updates may shift pixels) |

## 3. The five plain contracts

1. **Name and id:** `Name` is lowercase with dots (`tower.hit`); objects and groups share one namespace. Unfolded part/repeat members use `/` (`west_tower/roof`, `tower/3`); raw scene text forbids `/` (`scene.stroke_name`), shaders rewrite `/` to `_part_` (`OBJECT_TOWER_part_3`). `Name::object_id()` hashes the name alone (0 = background), so adding/moving objects preserves ids; collisions fail with `scene.id_twice`. Each piece carries `object` and per-object `id`.
2. **Size:** `Object` stores `size`, `class`, `size_reason`; `Group` stores `scale`. Validated only in `rendom-layout`.
3. **Time:** `Tick(i64)` at 48,000 ticks/s; `FrameRate` is a rational. `frame_to_tick` rounds up; `tick_to_frame` returns the first frame at or after a tick. `FilmTime` holds rate, end and `Strikes`. `When` (`"tower.hit+0.2"` or seconds) is never pre-resolved in scene files.
4. **State at a time:** `state_at(&Scene, &Strikes, Tick) -> FrameState` returns camera, named object world boxes and track values on CPU. A piece object reports its built-up box. If a film operator moves a solid object, `state_at` still succeeds and only that object's `ObjectState::space()` returns `operator.no_cpu_version`.
5. **Quality** (`rendom-render`): six fields — `size`, `samples`, `half_size` (pass names), `denoise`, `file`, `way`. Preview and final share one path (`Way::Full`); nothing else may branch on quality name. Fast uses its own raster path. `Way::Clay` / `Way::Raw` show the scene as-is (`clay.rs`: same motion and ray structures, `bands` + one key shadow for raw, no looks/light/memory/bakes, shared shaders, film distance function compiled once). Enforced by a test in `rendom-render` running `git grep -nE '"(clay|draft|final)"' -- 'crates/*/src/*' ':!crates/rendom-render/src/quality.rs' ':!crates/rendom-render/src/view.rs'`. Views select how to inspect a frame independently of quality. Their names live in `view.rs`.

## 4. Pieces, points and their attributes

`Table` holds named typed columns (`u32`, `i32`, `f32`, `vec3`, `vec4`, `turn`), one row per element:

| Attribute | Type | Meaning | Default |
|---|---|---|---|
| `id` | u32 | stable id within object | required |
| `rest_place`, `full_size` | vec3 | rest centre; full extents | required |
| `rest_turn` | turn | rest orientation | identity |
| `seed` | u32 | per-piece RNG seed | from object + id |
| `birth` | i32 | first active tick | always |
| `group` | u32 | piece group bitmask | 0 |
| `colour` | vec3 | material multiplier | white |
| `anchor_place`, `anchor_turn` | vec3, turn | pattern anchor (section 5) | foot centre, identity |
| `pattern_offset` | vec3 | pattern offset (section 5) | from seed, <= 64 m |
| `arrive` | i32 | ticks from strike to landing (usually <= 0) | — |
| `shape` | u32 | 0 = box; n = n-th entry of object's `shapes` (1-based) | 0 |

- All built-in columns above are **static**; operators write only `place`, `turn`, `size` (points: `place`, `radius`) and custom film attributes (`operator.writes_static`).
- **Shapes:** `Build::Pieces` may include convex `shapes` (`rendom_core::Shape`, <= 32 faces before bevels, each outward normal + distance), deduplicated on GPU and stored in a separate buffer only when used (no record growth). Mason presets (`{"stone": "corbel", ...}`) are unfolded by `rendom-parts`. `cut` lists 0-based cut faces kept flat (no relief/bevel/chip); `of` (`{"shape", "place", "size"}`) names the parent stone so cut parts share seamless exterior bevels, chips and relief when they share seed, stone and pattern point.
- **Meshes:** `Build::Mesh` loads glTF/glb via `rendom-mesh` (nodes unfolded, cofactor normals, Y-up/+Z-front -> Z-up/-Y-front, fitted to object box; `.gltf` digest covers referenced files). Layout, motion and bake treat a mesh as its box. On GPU each unique file is one compacted opaque BLAS over `[-1, 1]`; instance mask uses low 4 bits for boxes/shapes and high 4 bits for meshes. Unused in films without meshes. Hits return smooth normals flipped to the ray (never `leaves`) and offset to the smooth surface to avoid self-shadowing; `COLOR_0` (linear) multiplies look colour. Without `look`, meshes use `material.mesh` (`mesh_colours`); `"parts"` assigns looks by lowercase node, material or `node/material`. `Hit` does not grow: `trace` writes `skins` only when `rendom_look::asks_for_skins`. Alpha `MASK` (and `BLEND` at 0.5) splits opaque triangles from edge triangles (`Part::cut`) tested by `cutThere`, with stochastic coverage below 1 px. Animated meshes store per-moment nodes with `asset.extras.rendom.{ticks,box}` repeated in the scene so cache/identity checks need not open the `.glb`.
- **Named fields:** `Build::Field` with `shape` references `rendom-kit` or `film.shapes`; values resolve track -> `set` -> default (`Scene::shape_of`). Distance functions must return signed distance <= true distance (tested in `rendom-kit/tests/shapes.rs`). Shapes may declare `.exr` (first float layer, <= 4 channels) or `.rdl` `layers` sampled via `my.<layer>.at(uv)` (`(0,0)` lower-left). Outside trace/shadow, a field is its box.
- **Shape storage:** shapes live inline in the scene or in the table file (`TableFile::shapes` / `.rtab` `TableShapes`, covered by digest; both is `table.shapes_twice`). `table break` writes them to the table file (trap: 34,000 parts inline is 20 MB of scene JSON rewritten every revision).
- **Copies:** `Scene::models` defines static sub-objects around local origin; `Build::Copies` places instances via a table (`id`, `rest_place`, optional `variant`, `scale`, `lean`, `rest_turn`, `seed`, `colour`, `pattern_offset`, `group`, `birth`, operator columns). Copy id/seed/colour combine copy and body; pattern stays in metres. `lean` >= 0.5 (~12 % stretch) warns (`copies.leans_far`). Models hold only static solids/pieces; `table apart` expands copies into pieces for simulation (`simulate.copies`). Copies are excluded from light bakes.
- **Points:** same columns without size/turn/anchor, adding `rest_radius`; `full_size` distinguishes pieces from points. Non-unit `turn` fails with `attribute.no_turn`.
- **Object space:** in scene/table files, every `*_place` (except `anchor_place`) and `*_turn` (except `anchor_turn`) is in unturned object space. `Object::pieces()` / `points()` apply `at` and `yaw` once on CPU (`lift` stays upright); GPU always receives world space.
- **External tables:** `rendom.table/1` (`maker`, `columns`), verified by `digest` on load.
- **Custom film attributes:** extra columns upload as contiguous row-indexed buffers. In `film_surface`, `import names;` exposes `piece_<name>(hit)` (0 if absent; `Hit` does not grow; conflicting types across objects omit the helper). `rendom-render/src/values.rs` builds these buffers; engine-only motion columns (e.g. `spin`) are excluded.
- **`landed` vs `still`:** `Motion::landed` tests position only; `Motion::still` also requires no operator writing a film attribute (e.g. cooling). Light memory and bakes query `still`.
- **Row order and packing:** objects are concatenated in `Scene::by_name` order (independent of JSON order; trap: adding a name can shift tie-breaks on touching faces and lamp noise). Rows are sorted by `arrive` so landed pieces form a prefix (`Motion::landed(open, close)`), so row index is unstable — persist `id` or `seed`. GPU structs: `PieceRest` 112 B, `PieceNow` 48 B, `PointRest` 48 B, `PointNow` 16 B; size 0 = absent; 32-bit ticks cap films at ~12 h (`clock.outside`).

GPU memory in MB (1,000,000 B; ray structures from `docs/measurements.md`, Q2 & Q9a):

| | 3,142 stones | 100,000 pieces | 1,000,000 pieces | 2,000,000 points |
|---|---|---|---|---|
| Static record | 0.35 | 11.2 | 112 | 96 |
| Arrival columns (32 B) | 0.10 | 3.2 | 32 | — |
| Per-sample state (reused) | 0.15 | 4.8 | 48 | 32 |
| TLAS instances (64 B) | 0.20 | 6.4 | 64 | — |
| Ray structures (90 % landed + scratch) | — | 30 | 213 | — |

1,000,000 pieces + 2,000,000 points take ~0.6 GB.

## 5. Patterns never stretch or swim

A block is a window into solid material defined by three static values: **anchor** (`anchor_place`, `anchor_turn`), **`pattern_offset`**, and **`full_size`**.

- Hits compute **pattern point** in metres from the anchor along pattern axes in unturned local space (`PieceRest::pattern_point` / `patternPoint`). Materials read `pattern_point + pattern_offset`. No UV exists on pieces.
- Growth (`PieceNow::size`) expands out of the anchor (`PieceRest::middle`); faces touching the anchor stay fixed. **Never divide pattern point by size.**
- Shapes stretch onto `PieceNow::size`; bevels, chips and pattern point remain in metres (including on slanted faces). One-axis growth keeps the other two axes full.
- Fractured parts preserve their parent block's anchor and offset in local space (hence `anchor_turn`).
- Distance fields return rest-space metres by undoing object transforms; planes use object space from centre.
- Swapped pieces carry their pattern values. Detail finer than `pixel` (section 7) must fade out.

## 6. Operators

An `Operator` is a named pure function of tick, attributes and parameters (no cross-element state, no quality knowledge, no previous-frame state). A `Graph` is an ordered DAG of nodes; inputs must precede consumers, last node is output.

- **Knobs:** `Knob` (`rendom-core`) defines name, unit, range, default, one-sentence visual description and fine-tuning flag across materials, operators, lights and brushes. Engine operators default missing parameters (except moments) and reject out-of-range values (`operator.parameter`).
- Every engine operator has a CPU reference (`pieces_at`) tested against GPU (`card::Mover`, feature `gpu`). Film operators have no CPU version (`operator.no_cpu_version`) and never count as landed until a downstream `strike` or `stop`.

| Operator | Behaviour | Extra columns / notes |
|---|---|---|
| `arrival` | flies `start_place` -> rest over `flight` (`u ^ power`), arc `lift`, unwinds `spin`, stops dead at `land + arrive` | bit-identical at rest |
| `hang` | sways beside rest from `at` | `hang_offset` |
| `strike` | drives all home, dead stop at `land` | — |
| `stop` | freezes at rest from `at` | — |
| `fall` | ballistic drop, rests on `floor` | `fall_after`, `fall_speed`, `tumble` |
| `swap` | flies to another piece's pose (`with_swaps`) | `swap_place`, `swap_turn`; flying rows never count as landed |
| `grow` | opens along `axis` (`x`/`y`/`z`) from anchor | `arrive` |
| `noise` | spatially coherent displacement (pieces or points) | — |
| `drift` | endless wind advection through a box | `air_place` |
| `puff` | hit-born dust grain (`table make --builtin puffs`) | birth, place, velocity |
| `sway` | gusting `lean` on copies | `lean`; position stays fixed, never counts as landed |
| `shatter` | swaps whole stone for parts at `at + break_after` | `part`, `break_after` |
| `follow` | `slide`, `stop`, `keep`, `clear` around a surface | see lookback below |
| `attract` | pulls toward point, line, surface or home over `takes` | `attract_place` for `own` |

- **Surfaces** (`follow`/`attract`): `ball`, `box`, `floor`, or `film` (`film` is GPU-only -> `operator.no_cpu_version`). Pieces keep off by `reach` (box half-diagonal).
- **Lookback:** `follow` (`slide`/`stop`) integrates from `at` in <= 240 steps (`lasts / 240`), re-evaluating upstream nodes from `at` every time (no frame-to-frame state; up to 16 surface substeps near contact). Costs up to 240x upstream nodes; at most one per graph (`operator.follow_twice`), declared via `Window::looks_back`.
- **Pre-film generators** write a new `Table` once (allowed to populate static attributes):
  - `scatter`: blue-noise points on a field (`on_field`, GPU via `rendom_render::field::Field`) or pieces (`on_pieces`).
  - `fracture`: cuts stones into gapless blocks or convex shapes keeping seed/anchor/pattern/`block` and marking cut faces in `Shape::cut`; `keeps_whole` keeps whole stone as `part` 0; `with_burst`/`Blow` leaves stones beyond `2 * reach` intact.

### Baked cache

`rendom-cache`: one file per object (header: object, input digest, maker, first tick, step, row count, columns, per-frame offsets and SHA-256; constant columns stored once).

- `Reader::open` reads only the header; `stored(n)` reads one frame; `at(tick)` reads <= 2 and caches the last 4.
- Interpolation: linear for positions/scalars, slerp (shortest arc) for turns, step-hold for integers; clamped outside bounds.
- Validation errors: `cache.damaged`, `cache.outdated`, `cache.schema` (never returns partial data).
- Storage: 28 B/piece (place + turn) = 2.8 MB/frame for 100,000 pieces; identical frames deduplicate.

**Simulation (`simulate`):** always the last node. Upstream nodes run up to `at` (inclusive); afterwards places come from cache. Nodes sharing a name collide together (`docs/simulation.md` has solver trials, costs and limits).
- Only `rendom bake` computes, writing `baked/<name>/` (per-second caches + checkpoints, then `bake.json` last — absent `bake.json` means invalid). Per-second chained digests allow resume and extension.
- `rendom_sim::open(scene, time, folder)` is the sole validator (`Renderer::new` rejects missing/damaged/outdated caches; `Renderer::caches` feeds `FrameInputs::caches`).
- Inputs: state at `at`, obstacles, knobs and `rendom_sim::SOLVER`; times are relative to `at` (camera, lighting, looks and shifted strikes keep the bake).
- GPU samples the film distance field once; CPU solver is bit-identical across thread counts.
- Also writes `<object>.hits.<digest>.rtab` (`tick`, `place`, `strength` N·s, `speed` m/s, `stone`), referenced in `bake.json` for dust/sparks.
- Value-only film operators continue after `at` (`card::Mover::values_pass`) with baked poses overlaid.
- CPU `Motion::with_stored` supplies baked poses (`operator.not_baked` after `at` without it). Simulated pieces never count as landed, but a still pile is eligible for light memory.

## 7. Hits and film shaders

`Hit` (96 B, `hit.slang`) is uniform across pieces, planes and fields (place, distance, normal, object, pattern point, piece id, pattern offset, seed, colour, row, turn; `NO_PIECE` for fields/planes). Normal points outward; `leaves(hit, way)` (`Hit::leaves`) detects exit rays. `Now::trace_on` continues directly from `Hit::place` (crossing touching panes cleanly). Shaders reading piece records must use `restOf(hit.row)` and `storedRow(hit.row)` (`#include "rest.slang"`), never `rest[hit.row]`: when copies exist, `hit.row` packs a leading 1, copy index and body index in the low `Scene::copy_bits()` bits (`pieceRow` unpacks the moving row; films without copies compile plain indexing). Materials receive and return normals in pattern space.

**Separate trace and look passes:** passes write `Ray` (32 B), `trace` writes `Hit`, looks read `Hit`. Reload benchmark (measured on Volta): 780 ms in one monolithic shader, 190 ms with a quarter of looks, 50 ms per single-look pass. Each film hook lives in its own file and compiles into one pass:

| Hook | Scene field | Pass | Returns | Fallback |
|---|---|---|---|---|
| `film_distance(place, moment)` | `film.distance` | trace, shadow | distance (<= true), object, pattern point | none |
| `film_surface(hit, pixel, moment)` | `looks.<name>.surface` | one per look | `Surface` (`plainSurface(...)` fills defaults) | look's engine kind |
| `film_light(hit, surface, view, lit, light, moment)` | `film.light` | light | outgoing radiance for one `Light` | engine light |
| `film_air(place, moment)` | `film.air` | air | additive density and glow | engine fog |

- Signatures live in `film.slang`. **Looks, light and air never trace and never import field or ray structures.** `Surface` stays on GPU (stride from `rendom_shader::Layout`).
- `pixel` is projected pixel size in metres along the full path: `Camera::pixel_size(ray.travelled + hit.distance, height)`.
- `<look>.<value>` tracks animate any scalar engine-look parameter without shaders.
- **Panes as lights:** `material.pane` pieces act as emissive area lights automatically, scaled by `cast` (0 disables).
- **Pictures and screens:** looks may bind `picture` (PNG or numbered PNG sequence + `pictures.json` with `start`, `speed`, `fit`, `end`). `rendom_render::pictures` selects the source frame **once at shutter open**, generates mipmaps, and uploads that frame's buffer (`slang/pictures.slang`). `material.screen` maps onto the `-y` face of shared-anchor pieces (or object), runs light through the inverse tone curve (defaulting `fade_colour` to 0 and `saturation` to 1 unless set), and splits the front into ~96 one-sided emissive cell lamps weighted by `cast` (omitted on planes, models and `casts: false`).
- Generated `names` module (`import names;`) exposes `OBJECT_*` ids and buffer offsets `VALUE_*` / `LOOK_*` read via `filmValue` / `filmValue3`, so parameter edits never recompile shaders.

Pass buffer borders:

| Pass | Crate | Reads | Writes |
|---|---|---|---|
| `trace` | geometry | `Ray` / pixel | `Hit` / pixel |
| `shadow` | geometry | `Ray` list + count | `uint` / ray (1 free, 0 blocked) |
| `camera` | look | camera, sample | `Ray` |
| `surface.<look>` | look | `Hit`, `Ray` | `Surface` |
| `ask` | look | `Hit`, `Ray`, lights, sample | shadow `Ray` list |
| `light` | look | `Hit`, `Surface`, `Ray`, shadow results | sample radiance (`float3`, 12 B linear) + reflection `Ray` |
| `air` | look | `Ray`, `Hit`, shadow results | sample radiance (runs before `light` per bounce) |

- **Shadow rays:** `shadow` answers a flat list. `ask` offsets origins along the normal proportional to `pixel` (2 mm fails at 170 m and near the lens). Default 4 slots/pixel/sample (key, rim, one stochastic small light weighted by share, one fog point); zero-length rays return 1. Every ray carries `travelled` so geometry picks relief LOD. `rendom-look` owns slot count; `film_light` runs once per light.
- Material and light parameters live in GPU buffers (no recompile on value edits). Background compilation keeps the last good pipeline active until ready.

## 8. One frame

```text
FrameState -> per sample: move -> build -> camera
                -> (trace -> surface.* -> ask -> shadow -> air -> light) per bounce
                -> points -> add
           -> divide -> upsample half-size, denoise -> post -> read back -> writer
```

- **Samples:** each sample has its own shutter tick (`sample_tick(open, length, sample)`, clamped at `FrameState::shot_end`), primary ray and lens position; sample 0 is shutter open. Sample `k` is identical at any sample count, so drafts match prefixes of finals.
- **RNG:** `random::of_sample(seed, frame, pixel, sample, dim)` (dims 0–3 reserved for pixel/lens; `rendom-look` allocates >= 4) and `of_element(seed, dim)`. Stateless, no other source.
- **Accumulation:** samples sum in order `0..N` in f32, never split across processes; multi-threaded pixel accumulation (splats) uses integer atomics (`docs/measurements.md`, Q8).
- **Ray structures:** unit-box instances rebuilt per sample; landed pieces occupy a second TLAS rebuilt only when `Motion::landed(open, close)` changes. 24-bit row id per instance. Bevels and chips stay inside the box.
- **Named fields:** box instances that raymarch in `forms.slang`/`body.slang`; shader text depends only on the set of active kinds, so transforms and values live in buffers and compile nothing.
- **Shapes:** plane intersection inside `shape.slang` on box entry (up to 182 planes with edge/corner bevels). Relief and chips fade from 2 px down to 1 px per ray; omitted when a film has no shapes.
- **Copies:** one static BLAS per model (12 triangles/body; shaped bodies in non-opaque sub-part), one TLAS instance per copy. `sway` writes `lean` per sample (`lean.slang`); `Motion::still`/`standing` mark leaning copies moving so light memory stays exact.
- **Points:** `rendom-dust` splats against per-sample depth (`rendom-render/src/points.rs`), lit once/frame with one shadow ray, integer-atomic sum. Known limits: absent from water reflections and glass, additive only.
- **Overlap:** up to 2 frames in flight on GPU (`Runner::start` / `finish`); checking, packing and atomic writes run on worker threads; a frame is done only after rename to final path.

**Layers** (`rendom-image`):

| Layer | Format | Content |
|---|---|---|
| `color` | PNG `Rgb8`/`Rgb16` `Srgb`; EXR `Rgb16F` `LinearSrgb` | image (EXR is pre-tone-curve/grain) |
| `depth` | `R32F` | view-axis metres, sample 0 (0 = background) |
| `normals` | `Rgb16F` | world space, sample 0 |
| `motion` | `Rg16F` | pixel delta to next frame (+x right, +y down) |
| `ids` | `Rg32U` | `(object_id, piece_id)`, sample 0 (`0, 0` = background) |
| `mask.<name>` | `R16F` | object/group coverage across all samples |

**Identity:** `FrameInputs::identities(frames)` hashes the exact values a frame computes from during its shutter (`rendom-render/src/uses.rs`), never raw scene text. Conservative rule: when in doubt, include. `rendom_render::ENGINE` hashes the source, shaders, build scripts and dependency versions of pixel-affecting crates (`rendom-render/build/drawing.rs`, enforced by `rendom-render/tests/drawing.rs`; comments count, rustc version does not). Scene paths must be relative, `/`-separated, case-exact (`scene.path`). `rendom-jobs` appends the engine string behind the 32-byte digest; `job.json` records shader paths so `--dry-run` and `job status` work without the GPU. Driver and GPU are logged beside the frame, not hashed.
- **Always hashed:** frame index, ticks, samples, seed, quality, shaders, `ENGINE`, tracing mode, per-sample camera/tracks, `light.*`/`air.*`/`picture.*`/`material.pane`, post pass, planes/fields, active material kinds/shaders, object piece counts/shapes/`casts`.
- **From first piece birth:** rest records, look-readable film columns, `seen`, name, material.
- **File pictures:** content digest of the shown frame + `fit` only (verified as `picture.changed`; animated screens disable light bake).
- **Simulations:** `rendom_sim::Bake` from first sample after `at`, plus `at` until end.
- **Motion nodes:** `rendom_motion::uses` includes a node only while rows move in the shutter (film-attribute writers always count as moving; never compares rounded positions).
- **Film shaders:** any film light/air/post/operator/visible surface hashes all objects and looks; a film distance field hashes all materials.
- Non-visual metadata (`class`, `size_reason`, `groups`, JSON object order) never invalidates frames. Structs are destructured exhaustively without `..` so new fields fail to compile until classified. `FrameInputs::film()` / `identity()` are coarser whole-scene digests for in-process light memory and bakes.

**Errors & envelopes:** `Error` carries `code` (lowercase dotted, e.g. `scene.unknown_name`), `message`, `next`, optional `file`/`line` and `more`. Stdout is always one JSON `Envelope` (`{ok, command, data, next}` or `{ok: false, command, error}`), except bare `rendom`, `guide` and `help` (plain text unless `--json`). Exit codes: 0 ok, 2 usage, 3 not found, 4 conflict, 5 engine, 6 check refused.

**Reference pictures:** `tests/references/`, <= 4 MB each and <= 20 MB total (small crops preferred); all other renders go in `out/`.

### Time budget for the tower

Medians from `docs/measurements.md` (section 2: 3,000 boxes; Q9a: 90 % landed). **Bare 1080x1920 scene with one shadow and one reflection ray, without engine light, fog or materials:**

| Pass | 3,000 boxes / sample | 100,000 (90 % landed) | 1,000,000 (90 % landed) |
|---|---|---|---|
| move | <0.01 ms | 0.006 ms | 0.040 ms |
| build | 0.133 ms | 0.149 ms | 0.273 ms |
| trace + field + 1 shadow + 1 reflection | 0.90 ms | 0.636 ms | 0.358 ms |
| **Frame** | 16.6 ms (16 spp) | 6.4 ms (8 spp) | 5.4 ms (8 spp) |

Do not compare across columns (higher counts occlude more view). Exceeding 2x budget requires explanation.

## 9. Core runtime entry points and open gaps

### Free cloth

A static mesh can set `build.cloth_setup.kind` to `"sheet"` and give it a `free` object with `pins`, surface `weight` in kg/m², and `drag`. Use a consistently wound, triangulated surface. Coincident drawing vertices are joined in the simulation. The renderer refines only the free sheet's drawing surface, keeping its pins, boundary and authored creases. The two sides retain the mesh's materials and UVs.

Each pin selects a `point` or a straight boundary `edge` in the imported mesh's engine axes, before scene placement. The section must have vertices within 2 mm. With no target, the pin holds the authored point. `from` sets the target of a point. `from` and `to` set the ends of a pinned edge. Targets can be world points or `{"object":"pole","at":[0.08,0,1.3]}` with an offset in the rigid object's local axes. An edge can instead specify `"line":{"object":"wash_line","span":[0.2,0.5]}` to follow that part of a solved two-ended rope, measured as fractions of its length. Match the rest edge length to the span along the rope. A pin's `release` accepts a time or named strike.

The sheet runs at 60 Hz with the coat's edge constraints, face drag and contact projections. It receives the shared wind and the solved rope positions. It separates nearby layers and shortens unresolved crossing sweeps when a layer hits the floor. `cloth_setup.touch` names solid or rigid-mesh contacts in addition to the floor. Set `cloth_setup.preroll` for the cut's run-up. The poses use the same disk cache and skinning path in Fast, Final and serve.

- **GPU & graph:** `rendom_gpu::Device` (one per process), `rendom_graph::Graph` + `Runner` (`start`/`finish`), `Kernels::reload` between frames. Open gap: off-thread shader compilation in `rendom-graph`.
- **Rendering:** `rendom_render::Renderer::new(gpu, film, quality)`, `start`/`finish`, `for_file`, `Parts::simple` (`parts.rs` plugs in `Mover`, `Geometry`, `Look`).
- **Queue & checks:** `JobQueue::open_with_verify` commits a `FrameTicket` only after atomic file rename (`rendom-output`). Open gap: finer damaged-region checks in `rendom-check`.

## 10. Who writes which file

`rendom-core/tests/borders.rs` enforces non-overlapping ownership and keeps the shared contracts outside all 15 entries. The contracts are `Cargo.toml`, `Cargo.lock`, `crates/rendom-core/src/lib.rs` and `tests/fixtures/first/scene.json`.

```text files
first-frame: crates/rendom-render/** crates/rendom-cli/Cargo.toml crates/rendom-cli/src/still.rs crates/rendom-cli/tests/still.rs
motion: crates/rendom-motion/** tests/fixtures/motion/**
geometry: crates/rendom-geometry/** crates/rendom-mesh/**
water: crates/rendom-water/**
look: crates/rendom-look/**
film: crates/rendom-scene/** crates/rendom-act/** tests/fixtures/tower/**
operations: crates/rendom-cli/src/commands/** crates/rendom-cli/tests/commands/** crates/rendom-cli/tests/commands.rs
layout: crates/rendom-layout/**
clock-and-revisions: crates/rendom-clock/** crates/rendom-store/**
sheets: crates/rendom-sheet/**
guide: crates/rendom-cli/src/main.rs crates/rendom-cli/src/table.rs crates/rendom-cli/src/guide.rs crates/rendom-cli/src/guide/** crates/rendom-cli/tests/guide.rs docs/guide/**
kit: crates/rendom-kit/**
form: crates/rendom-form/**
parts: crates/rendom-parts/**
letters: crates/rendom-letters/**
```

- `tests/fixtures/first/` is shared and read-only (`scene.json`, `time.json`, `field.slang`, `grey_stone.slang`).
- `Scene`, `state_at` and operator types are shared contracts: additions are allowed, breaking changes require proposal.
- Only `rendom-cli` prints; library crates expose functions, CLI commands live in `crates/rendom-cli/src/commands/`, one file per noun.

## 11. Worked example: the tower's flying stones

Shortened scene object (one object per material):

```json
{"name": "tower_wall", "class": "tower", "size": [11.4, 11.4, 35.2], "at": [14, 4, 17.6], "look": "slate_wall",
 "build": {"kind": "pieces",
  "table": {"id": {"u32": [0, 1]}, "seed": {"u32": [2086981357, 1118887812]},
   "rest_place": {"vec3": [[5.04, 0.77, -17.26], [4.89, 1.51, -17.27]]}, "full_size": {"vec3": [[0.43, 0.62, 0.65], [0.44, 0.81, 0.65]]},
   "start_place": {"vec3": [[56.7, -5.0, -36.0], [66.4, 37.0, -41.6]]}, "spin": {"vec3": [[2.4, -3.4, 0.1], [0.5, -2.8, 0.2]]},
   "lift": {"f32": [5.2, 7.0]}, "arrive": {"i32": [-137934, -137286]}},
  "operators": [{"name": "fly", "operator": "arrival", "set": {"land": "tower.hit", "flight": 0.62, "power": 2.2}}]}}
```

In real scenes `"table"` is external (`{"file": "tables/tower_wall.<digest8>.json", "digest": "<sha256>"}`). Places are relative to `at` (`[14, 4, 17.6]`), unturned; `Object::pieces()` transforms them to world space.

Sample 3 of frame 40:
1. `state_at` gives camera; `sample_tick` gives tick 80,750 (half-open shutter). No earlier frame is read.
2. `arrival` runs on GPU for unlanded rows (stone 0 landed at `192,000 - 137,934 = 54,066`).
3. `Motion::landed` splits landed prefix (cached TLAS) from moving instances (rebuilt).
4. `trace` produces `Hit` with the stone's invariant pattern point.
5. `surface.slate_wall` shades at `pattern_point + pattern_offset`, `light` illuminates, sample accumulates.

Moving `tower.hit` on a retake shifts all landings without editing the scene.

## 12. Dependencies and licences

All dependencies permit commercial use (MIT, Apache-2.0, BSD, ISC, Zlib, 0BSD, Unlicense or Unicode-3.0; verify via `cargo tree --workspace --format "{p} {l}"`):

- **MIT / Apache-2.0:** serde, serde_json, sha2, ash, cc, half, thiserror, png, crossbeam-channel, tempfile, gltf
- **Zlib / Apache-2.0 / MIT:** bytemuck, fontdue, zune-jpeg
- **BSD-3-Clause:** exr
- **DejaVu font licence:** beside fonts in `rendom-sheet/assets/fonts`
- **Apache-2.0:** rapier3d, parry3d (physics for `rendom bake`, uncalled when only rendering)
- **MIT:** bincode
- **Apache-2.0 with LLVM exception:** Slang 2026.24.2 (external tool)

**Foreign code:** RNG mixing uses the MurmurHash3 finalizer (`aappleby/smhasher`, public domain), credited at both call sites.

**Public repository rule:** no names of films, studios or artists, no private files or local machine inventories in docs, guide, code, tests or examples. Films live outside the repo; tests read only `tests/fixtures`. Every foreign snippet is listed above with source and licence.
