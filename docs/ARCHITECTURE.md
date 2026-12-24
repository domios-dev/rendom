# Architecture of RENDOM

How the crates divide the work and talk to each other. Read it as a whole before you write in any crate. Sizes are in `docs/SCALE.md`, commands in `docs/AGENT_WORKFLOW.md`, times in `docs/measurements.md`.

**What counts.** The types in the code count; this text explains them. Where they differ, tell Lovelace. `rendom-core`, `tests/fixtures/` and this file change only through Lovelace, because everybody builds on them. If a border does not fit your work, send a proposal and do not repair it silently.

## 1. The crates

Dependencies point one way. `rendom-core/tests/borders.rs` compares this list with every `Cargo.toml` and fails when a crate uses one that is not listed. Tests and examples may use more (`[dev-dependencies]`).

```text dependencies
rendom-core:
rendom-image:
rendom-jobs:
rendom-store:
rendom-shader:
rendom-shading:
rendom-gpu: rendom-shader
rendom-graph: rendom-gpu rendom-shader
rendom-output: rendom-image
rendom-check: rendom-image rendom-output
rendom-clock: rendom-core
rendom-cache: rendom-core
rendom-motion: rendom-core rendom-gpu rendom-shader rendom-graph
rendom-scene: rendom-core rendom-motion
rendom-layout: rendom-core rendom-scene
rendom-sheet: rendom-core rendom-image rendom-output
rendom-geometry: rendom-core rendom-gpu rendom-shader rendom-graph
rendom-look: rendom-core rendom-scene rendom-gpu rendom-shader rendom-graph rendom-shading
rendom-dust: rendom-core rendom-gpu rendom-shader rendom-graph
rendom-render: rendom-core rendom-scene rendom-motion rendom-cache rendom-geometry rendom-look rendom-dust rendom-gpu rendom-shader rendom-graph rendom-image
rendom-cli: rendom-core rendom-scene rendom-motion rendom-cache rendom-layout rendom-clock rendom-store rendom-sheet rendom-render rendom-gpu rendom-shader rendom-graph rendom-image rendom-output rendom-check rendom-jobs
```

| Crate | Owns | Does not own | Main public types | Error codes |
|---|---|---|---|---|
| `core` | shared words: names, time, camera, attributes, records of piece, point and hit, random numbers, digest, errors; the same in `slang/` | anything that acts | `Name`, `Tick`, `FilmTime`, `Table`, `PieceRest`, `PieceNow`, `Hit`, `Error` | `name.` `clock.` `attribute.` `digest.` |
| `motion` | operators: declaration, graph, processor version, Slang | ray structures, drawing | `Operator`, `Graph`, `pieces_at`, `landed_rows` | `operator.` |
| `scene` | objects, groups, shots, state at a time | relations, revisions, quality | `Scene`, `FrameState`, `state_at` | `scene.` |
| `cache` | file format and reader of a bake | simulation | `Reader`, `Header` | `cache.` |
| `geometry` * | ray structures, marching, hits, data layers | how pieces move, light | its passes, `trace.slang` | `geometry.` |
| `look` * | light, fog, water, sampling plan, post in the frame | materials as such (`shading`) | its passes, `shade.slang` | `look.` |
| `dust` * | drawing points, after the tower | how points move | its passes | `dust.` |
| `render` | joins the passes of a frame, reads back; quality, identity of a frame | files, queue | `Quality`, `FrameInputs` | `quality.` `render.` |
| `layout` * | relations, solver, size classes, check, probe, camera by intent | the plain types | text to `Scene` | `size.` `place.` `block.` `scale.` `camera.` `probe.` |
| `clock` | `clock.json`; hands out `FilmTime` | the type `Tick` | its own | `clock.` |
| `store` | revisions, undo, dry run, variants on plain JSON | what the JSON means | its own | `store.` `variant.` |
| `sheet` | contact sheets, scale sheet, comparison, `clip.json` | drawing the frames | its own | `sheet.` `compare.` |
| `cli` | words to calls, answers to JSON | any calculation | program `rendom` | `cli.` |

\* Not there yet; its worker creates it. The rest of the list is in section 9.

- `cargo test` for core, motion, scene, cache, layout, clock, store and sheet needs neither a graphics card nor the Slang tools. Therefore the card part of `rendom-motion` sits behind its feature `gpu`, which `rendom-render` switches on.
- `rendom-scene` does not depend on `rendom-render`. So no type of the scene can know how well a frame is drawn.
- Light and post are one crate: one worker, the same constants.
- One device per process. **No lock lets only one process use the card.**

## 2. Conventions

- **Space.** Metres. Z up, X right in the picture, the camera looks towards +Y. Right-handed: X × Y = Z.
- **Turns.** Unit quaternion `[x, y, z, w]`, from the thing's own axes to the world, positive counterclockwise seen from the tip of the axis. `yaw` in the scene text is in degrees around Z.
- **Size** is always full width, depth and height, never half.
- **Colour.** Linear, Rec.709 primaries, everywhere up to the tone curve. PNG is written as sRGB, video as BT.709.
- **Picture.** x from 0 left to 1 right, y from 0 top to 1 bottom. `Camera::direction` and `Camera::screen` are the only definitions.
- **Memory.** Records consist of 4 byte words in groups of 16 bytes. Rust `repr(C)`, Slang scalar layout and std430 agree. `rendom-core/tests/layout.rs` compares place and size of each field with stored numbers and with the Slang text.

**Tolerances**, for places up to 250 m from the zero of the world:

| Compared | At most |
|---|---|
| Place, pattern point, hit on a piece: card against processor | 0.25 mm |
| Hit on a distance field | 1 mm |
| Turn | 0.0001 rad |
| At rest: place, turn, size | nothing, bit for bit |
| The same frame again, same shader binary, driver and card | nothing, bit for bit |
| Stored reference pictures | small, set by `rendom-check`; a new driver may change pixels |

## 3. The five items of the council

**1. Name and id.** `Name` is lower case with dots: `tower.hit`. Objects and groups share one set of names. `Name::object_id()` is calculated from the name alone, so adding or moving other objects changes no id; 0 is the background. Two names with one number are refused (`scene.id_twice`). Each piece carries `object` and its own `id` within the object.

**2. Size.** `Object` has `size`, `class` and `size_reason`; `Group` has `scale`. They are carried here and judged only in `rendom-layout`.

**3. Time.** `Tick(i64)`, 48,000 per second. `FrameRate` is a fraction. `frame_to_tick` rounds up; `tick_to_frame` gives the first frame at or after a tick, and an event belongs to this frame. These two functions are the only ones; nobody writes his own. `FilmTime` holds rate, end and `Strikes` (name to tick). `When` is a time as written in a scene: `"tower.hit+0.2"` or plain seconds. The scene never holds a finished time of a strike.

**4. State at a time.** `state_at(&Scene, &Strikes, Tick) -> FrameState`: camera, the world box of every named object, and the values of all tracks. Pure, no card. A solid object is followed in flight. A thing of many pieces has the box it is built up to, at every moment: it is one object with one size.

**5. Quality** (`rendom-render`) has five fields: `size`, `samples`, `half_size` (names of passes), `denoise`, `file`. It is given to the renderer beside the scene. Preview and final are one path; nothing may ask which one is drawn. Proof: `git grep -nE '"(draft|final)"' -- 'crates/*/src'` finds only `quality.rs`. The sample counts there are first values for the tower proof to set.

## 4. Pieces, points and their attributes

`Table` is the one data model: named, typed columns, one row per element. Types: `u32`, `i32`, `f32`, `vec3`, `vec4`, `turn`. It is what a scene file holds and what a script writes.

| Attribute | Type | Meaning | If left out |
|---|---|---|---|
| `id` | u32 | stable number in the object | needed |
| `rest_place`, `full_size` | vec3 | middle at rest; full size | needed |
| `rest_turn` | turn | turn at rest | upright |
| `seed` | u32 | all random choices of the piece | from object and id |
| `birth` | i32 | exists from this tick | always |
| `group` | u32 | one bit per named group of pieces | 0 |
| `colour` | vec3 | multiplies the material | white |
| `anchor_place`, `anchor_turn` | vec3, turn | holds the pattern, section 5 | middle of the foot, no turn |
| `pattern_offset` | vec3 | section 5 | from the seed, up to 64 m |
| `arrive` | i32 | ticks from the strike to its arrival, mostly below 0 | - |

- All of these are **static**. An operator writes only `place`, `turn`, `size` (points: `place`, `radius`) and attributes of the film. A declaration that wants to write a static one is refused (`operator.writes_static`).
- Points have the same, without size, turn and anchor, but with `rest_radius`.
- **A film adds a value** by adding a column with a new name. It goes to the card as its own buffer without gaps, with the row as index.
- **Order.** Rows of pieces are sorted by `arrive`, so the landed ones are always the first so many: `landed_rows(table, graph, strikes, tick)`. The row is therefore not a name. Whatever has to stay the same from frame to frame uses `id` or `seed`.
- **On the card** the built-in columns are packed: `PieceRest` (112 bytes, uploaded once), `PieceNow` (48 bytes, one per time sample), `PointRest` (48), `PointNow` (16). Size 0 means: not there. Ticks have 32 bits there, enough for twelve hours.

Memory from this layout, in MB of 1,000,000 bytes. The ray structures come from `docs/measurements.md`, questions 2 and 9a.

| | 3,142 stones | 100,000 pieces | 1,000,000 pieces | 2,000,000 points |
|---|---|---|---|---|
| Static record | 0.35 | 11.2 | 112 | 96 |
| Columns of the arrival (32 bytes) | 0.10 | 3.2 | 32 | - |
| State of one time sample, written over by the next | 0.15 | 4.8 | 48 | 32 |
| Instances for the ray structure (64 bytes) | 0.20 | 6.4 | 64 | - |
| Ray structures, 90 % landed, with scratch | - | 30 | 213 | - |

All of it together, a million pieces and two million points, is 0.6 GB. It fits the card many times.

## 5. Patterns never stretch or swim

A block is a window into solid stone. Each piece has three values that never change: the **anchor** (a point and a turn in its own space), its **pattern offset**, and its **full size**.

- The hit gives the **pattern point**: metres from the anchor, along the pattern's axes, in the block's own unturned space. `PieceRest::pattern_point` and `patternPoint` in Slang are the one definition. A place 20 cm from the anchor always shows the same stone.
- The material gets `pattern_point + pattern_offset`. There is no UV, in no type.
- The size at a moment is `PieceNow::size`. When a block grows, it grows out of its anchor (`PieceRest::middle`): faces that touch the anchor stand still, the others move outward through the stone. **Never divide the pattern point by a size.**
- **Growing along one axis** keeps the other two sizes full from the start.
- Parts of a broken piece keep the anchor and offset of their block, expressed in their own space. That is why the anchor has a turn. `rendom-core/tests/pattern.rs` shows it.
- **A distance field** gives its own pattern point: the place in the field's space at rest, in metres. The film function undoes exactly the moves and turns it has made. A plane uses the space of its object, from the object's middle.
- When two pieces swap places, each takes its values along, because they belong to the row and not to the place.
- When a pattern has details finer than `pixel` (section 7), they must fade out.

## 6. Operators

An operator is a **named shader function**, built in or from the film, with declared attributes and parameters (`Operator`). It is a pure function of tick, attributes and parameters. It knows no other element, no other tick and no quality. So each frame can be drawn alone.

A `Graph` is plain data: a list of nodes, each with a stable name, its operator, its inputs and its parameters. An input must stand earlier in the list, so a circle cannot be written. The last node is the result. A node view can later read and write the same data. There is no compiler for expressions.

- `Operator::check` and `Graph::check` name all mistakes at once.
- Each engine operator has a plain version on the processor, against which the card is tested. `pieces_at` is the way in.
- **`arrival` exists.** A piece waits at `start_place`, flies for `flight` seconds with progress `u ^ power`, loses its `spin` on the way and stops dead at `land + arrive`. `lift` is the height of its arc. From that tick on it is at rest bit for bit.
- Operators that **create** elements (scatter, fracture, copy to points) run once, before the film, and write a new `Table`. They may fill static attributes; those in a graph may not.
- What needs history is baked, see below.

### Baked cache

One file per object (`rendom-cache`; its first page describes each byte). The header says: object, digest of everything it was made from, maker, first tick, step, number of rows, columns, and place and SHA-256 of each stored frame. Columns that do not change are stored once.

- `Reader::open` reads the header only. `stored(7)` reads frame 7 and no other. `at(tick)` reads at most two.
- Between stored frames places and numbers go straight, turns go the shorter way at even speed, whole numbers keep the earlier value. Before the first and after the last frame the motion stands still.
- Wrong or missing bytes: `cache.damaged`. Made from other values: `cache.outdated`. Another version: `cache.schema`. None of these gives data.
- Place and turn take 28 bytes per piece: 100,000 pieces need 2.8 MB for each stored frame.
- In the scene a baked object is a `pieces` object. Its reading node comes with the simulation task.

## 7. Hits and film shaders

`Hit` (80 bytes, `hit.slang`) is the same for a piece, a plane and a field: place, distance, normal, object, pattern point, piece id, pattern offset, seed, colour, row. For a field or plane, piece and row are `NO_PIECE`, the seed is the object's id and the colour white.

A film brings one Slang file and lists in its scene which functions it holds. `film.slang` has the signatures and types:

| Function | Gives | Without it |
|---|---|---|
| `film_distance(place, moment)` | distance, object and pattern point; never more than the true distance | no field |
| `film_surface(hit, pixel, moment)` | colour, roughness, normal, metal, glow | material named by the object's `look` |
| `film_light(hit, surface, view, moment)` | light that leaves the surface | light of the engine |
| `film_air(place, moment)` | density and glow, added to the engine's fog | fog of the engine |

- `pixel` is the size of a pixel at the hit in metres, over the whole way including reflections (`Camera::pixel_size`).
- `rendom-render` writes a small module `names` for each film: `OBJECT_BALL` for the object `ball`, `VALUE_WINDOW_LIGHT` for the track. Not there yet; the fixture writes the number itself.
- The crates plug in through these Slang functions. The first frame supplies simple ones, geometry and look replace them:
  - `trace.slang`: `bool trace(float3 from, float3 way, float farthest, FilmMoment moment, out Hit hit)` and `bool blocked(...)` with the same inputs, for shadows.
  - `shade.slang`: `float3 shade(Hit hit, float3 view, float pixel, uint2 at, uint sample, FilmMoment moment)`.
- **Materials and lights** are named blocks of numbers in the scene (`looks`: kind and values). `rendom-look` knows the kinds, their units and defaults, refuses unknown ones, and puts them into a buffer. So a new value needs no compile.
- Shaders compile on another thread. The old pipeline stays in use until the new one is ready; a changed line takes 2.0 s (`docs/measurements.md`, question 5).

## 8. One frame

```text
FrameState -> for each sample: move -> build -> trace -> shade -> points -> add
           -> divide -> half size up, denoise -> post -> read back -> writer
```

**Samples.** Each sample has its own moment in the shutter, one ray per pixel and its own place on the lens. `sample_tick(open, length, sample)` gives the moment. The shutter opens at the frame's tick, sample 0 is that very moment, and the camera and all pieces are asked for each moment anew. If a cut (`FrameState::shot_end`) lies inside the shutter, `length` ends there. Sample 5 is the same at any count, so a draft uses the first samples of the final.

**Random numbers.** `random::of_sample(film seed, frame, pixel, sample, dimension)`, and `of_element(seed, dimension)` for what belongs to a piece. No other source, no state. Dimensions 0 to 3 are taken (pixel, lens); from 4 on `rendom-look` shares them out in one list. Evenly spread sequences are built on top of these.

**Adding up.** Samples are added in the order 0, 1, 2 ... in 32 bit floats, never split over processes. Where several threads add to one pixel, they add whole numbers (`docs/measurements.md`, question 8).

**Pieces in ray structures.** Instances of one unit box, rebuilt for each sample. Landed pieces lie in a second structure that is rebuilt only when `landed_rows` at the shutter's opening has changed. Each instance carries its row in 24 bits. A piece may have bevels and chips by its seed, always inside its box.

**Points** are drawn as splats against the depth of the same sample, by `rendom-dust`, after the tower. Each point is lit once per frame with one shadow ray. Its light is added in whole numbers. `rendom-render/src/points.rs` is the slot, so `rendom-dust` needs no file of others. Known limits: points are missing in water reflections and in glass, and they only add light. Room is left for a second splat pass through the mirrored camera and for a small set of larger points in the ray structure. Neither is built now.

**Overlap.** Frame 2 is drawn while frame 1 is read back and written. `Runner::start` returns at once, `finish` gives the pixels, the writer runs on its own threads. A frame counts as done only when its file has its final name.

**Layers.** The formats are those of `rendom-image`:

| Layer | Format | Content |
|---|---|---|
| `color` | PNG `Rgb8` or `Rgb16`, `Srgb`; EXR `Rgb16F`, `LinearSrgb` | the picture; EXR before tone curve and grain |
| `depth` | `R32F` | metres along the view axis, sample 0; background: infinite |
| `normals` | `Rgb16F` | in the world, sample 0 |
| `motion` | `Rg16F` | way to the next frame in pixels, x right, y down |
| `ids` | `Rg32U` | object id and piece id, sample 0; background 0, 0 |
| `mask.<name>` | `R16F` | covered share by an object or group, all samples |

**Identity.** `FrameInputs::identity()` is a SHA-256 over: frame number, scene, frame rate, strikes, all film and engine shaders, quality, caches, engine build, and the way of building and tracing. `rendom-jobs` gets its 32 bytes. Driver and card are written beside the frame, not into the identity. Consequence: a changed scene value or strike makes **every** frame of the film outdated.

**Errors.** `Error` has `code`, `message`, `next`, and `file` and `line` where they apply; `more` holds further failures of the same run. **Codes are lower case with a dot: `scene.unknown_name`.** `Envelope` writes `{ok, command, data, next}` or `{ok: false, command, error}`. Exit codes: 0 good, 2 usage, 3 not found, 4 conflict, 5 engine, 6 refused by a check. Crates without `rendom-core` have their own error types with code, message and next step; `rendom-render` and `rendom-cli` translate them, each in one file.

**Reference pictures.** Approved PNGs live in `tests/references/`: at most 4 MB each and 20 MB together, small crops preferred, only after Lovelace has accepted them. All other renders stay in `out/`.

### Time budget for the tower

Median on the card, from `docs/measurements.md`, section 2 (3,000 boxes, instances with fast build, 8 and 16 samples) and question 9a (90 % landed). **It is a bare scene at 1080x1920 with one shadow and one reflection ray, without our light, fog and materials.** Those have no numbers yet; the tower proof brings them.

| Pass | 3,000 boxes, per sample | 100,000, 90 % landed | 1,000,000, 90 % landed |
|---|---|---|---|
| move | under 0.01 ms | 0.006 ms | 0.040 ms |
| build | 0.133 ms | 0.149 ms | 0.273 ms |
| trace with field, one shadow, one reflection | 0.90 ms | 0.636 ms | 0.358 ms |
| **Frame** | 16.6 ms (16 samples) | 6.4 ms (8 samples) | 5.4 ms (8 samples) |

More pieces trace faster there only because near stones cover the view. Do not compare columns. A pass above twice its budget is explained in the report.

## 9. Crates that exist

As they are on main. Their own documentation has the details.

| Crate | What you call | Not there yet |
|---|---|---|
| `rendom-gpu` | `Device` (one per process), `Kernel`, `Buffer`, `Image`, `Accel`, `Instance` (64 bytes), `unit_box`, `scene_accel` | codes in the new form (now `GPU_DEVICE_LOST`) |
| `rendom-graph` | `Graph`: `pass(...).read().write().update().constants().threads()`, `build_scene`, `read_back`; `Runner`: `start`, `finish`; `Finished` with pixels and `Report` (time per pass) | the same |
| `rendom-shader` | `Compiler::compile(&ShaderSource)`, `Error` with file, line, column; cache on disk | the same; compiling on another thread with the old kernel kept |
| `rendom-image` | `Image`, `Layer`, `Frame`, `FrameMetadata` (tick, frame rate as fraction) | - |
| `rendom-output` | `FrameWriter::submit(FrameWriteJob)`, `write_png`, `write_exr`, `VideoEncoder` | - |
| `rendom-check` | functions on images and folders, each gives a `CheckResult`; strikes come in as a list of ticks | - |
| `rendom-jobs` | in its lane, not on main: `JobQueue::open(folder, JobSpec)`, `run`, `progress`; `FrameSpec` with number and identity; `JobMode` full or gentle | tickets, so that a process has several frames under way and a frame is done only after its file is written; the question to the caller whether a recorded result is still there |
| `rendom-shading` | empty | all |
| `rendom-store`, `rendom-clock`, `rendom-sheet` | in work | all |

## 10. Who writes which file

`rendom-core/tests/borders.rs` checks that no file has two owners.

```text files
first-frame: crates/rendom-render/** crates/rendom-cli/Cargo.toml crates/rendom-cli/src/main.rs crates/rendom-cli/src/still.rs crates/rendom-cli/tests/still.rs
motion: crates/rendom-motion/** films/motion/**
geometry: crates/rendom-geometry/**
look: crates/rendom-look/**
film: crates/rendom-scene/** films/tower/make_tower.py films/tower/tower.scene.json films/tower/time.json films/tower/film.slang
operations: crates/rendom-cli/src/commands/** crates/rendom-cli/tests/commands/** crates/rendom-cli/tests/commands.rs
layout: crates/rendom-layout/**
clock-and-revisions: crates/rendom-clock/** crates/rendom-store/**
sheets: crates/rendom-sheet/**
```

| Worker | Test command | Start from |
|---|---|---|
| first frame | `cargo test -p rendom-render -p rendom-cli` | fixture, `Runner`, `arrival.slang` |
| motion | `cargo test -p rendom-motion --features gpu` | `operator.rs`, `evaluate.rs` |
| geometry | `cargo test -p rendom-geometry` | `piece.slang`, `hit.slang`, `pieces_at` as mover |
| look | `cargo test -p rendom-look` | `Hit`, `Surface`, `looks`, fixture |
| film | `cargo test -p rendom-scene` | `scene.rs`, `state.rs`, the tables in `films/tower/` |
| operations | `cargo test -p rendom-cli --test commands` | `Envelope`, `FrameInputs`, `rendom-jobs` |
| layout | `cargo test -p rendom-layout` | `Scene`, `FrameState`, `Camera::screen` |
| clock and revisions | `cargo test -p rendom-store -p rendom-clock` | `FilmTime`, `When`, `Error` |
| sheets | `cargo test -p rendom-sheet` | `Image`, layer `ids` |

- The **fixture** `tests/fixtures/first/` is shared and read only: `scene.json`, `time.json`, `film.slang`. A plane, a ball as field, a resting and a flying box, a wall of four pieces, a cut.
- `Scene`, `state_at` and the operator types are contracts, too. Their owner may add to them, but tells Lovelace before changing what is there.
- Crates never print. The CLI alone writes JSON to standard output.
- Library crates offer functions; commands for them are written in `commands/`, one file per noun.

### Corrections the tasks need

**First frame (AE-22).** The commands need a time file: `--time tests/fixtures/first/time.json`. Frame 0 shows the box still waiting; use frame 20 (in flight) and 24 (landed). Compare memory through `rendom_shader::Layout`; a comparison of the texts exists. Parts of a frame are core, motion, scene, shader, gpu, graph, render, image, output, check, cli; not cache and jobs. Simple `trace.slang` and `shade.slang` live in `rendom-render/slang/`. Leave `src/points.rs` as an empty slot. Create the module `names`.

**Motion (AE-12).** Test command with `--features gpu`. The draft's arc and turn are now `lift` and `spin`. New: `landed_rows` must stay right for every motion, also for a fall after the landing. Arrival times are relative to a strike. The own film folder of the fixture is `films/motion/`. Copy to points writes a table before the film.

**Geometry (AE-5).** Add: the second structure for landed pieces; the plane as a third kind of thing; bevels stay inside the box. "Time samples" are the samples of section 8. The mover of the fixtures is `pieces_at`. Also `blocked` for shadows.

**Look (AE-6).** One crate, `rendom-look`, instead of light and post. Stills cannot come through the CLI, which is written at the same time: use an example of the crate. It reads `looks` of the scene and owns the list of random dimensions from 4 on. Denoising is one switch in `Quality`.

**Film (AE-7).** Revisions are gone from here; they are in `rendom-store`. `rendom scene validate` does not exist: use `Scene::read` in a test. From the layout tables: sort stones by arrival; write `arrive` as ticks before `tower.hit` (frame 96); one object for each of the three materials, together in the group `tower`; spin and lift as columns; panes as pieces with a track `window_light`; the core as a distance field that rises. The seven names of files are above; the tables belong to the layout designer. Strikes for the checks are a plain list of ticks.

**Operations (AE-8).** Files `src/commands/` and tests only; `main.rs` calls them already. Every scene change makes all frames of a film outdated, not only some. Finish a frame's ticket after its file is written. The film clock may not be ready: read `FilmTime` as JSON until then.

**Layout (AE-24).** `Group` with `scale`, and the plain `Object`, exist in `rendom-scene`; own only relations and wishes. The result must have a `looks` entry for each `look`; the example in section 3 has none, so give defaults. `clock` in the example's text is not a key of the plain scene. A thing of many pieces has its built-up box at any time, so `place.floating` needs no knowledge of flights.

**Clock and revisions (AE-23).** The result for the renderer is `FilmTime`. Use `When` for strikes with seconds added. Errors as in section 8.

**Sheets (AE-25).** The id layer holds numbers; take a list of name and `ObjectId` for the names. Object is the first channel, piece the second. The size of the picture is `Quality::size`.

**Later tasks.** *Agent commands (AE-26)*: relations become places in the CLI, by a call to `rendom-layout` before `rendom-scene`; no change in the scene crate. "Exactly the frames that change" is not possible with one identity over all strikes; ask for "all frames", or for a finer identity as a task. *Dust (AE-13)*: `rendom-dust` and `rendom-render/src/points.rs`. *Operators (AE-14)*: scatter and fracture run before the film. *Simulation (AE-15)*: also writes the cache's writer. *Shading (AE-20)*: its input is `pattern_point + pattern_offset`.

## 11. Worked example: the tower's flying stones

The scene, shortened. The stones of one material are one object:

```json
{"name": "tower_wall", "class": "tower", "size": [11.4, 11.4, 35.2], "at": [14, 4, 17.6], "look": "slate_wall",
 "build": {"kind": "pieces",
  "table": {"id": {"u32": [0, 1]}, "seed": {"u32": [2086981357, 1118887812]},
   "rest_place": {"vec3": [[19.04, 4.77, 0.34], [18.89, 5.51, 0.33]]}, "full_size": {"vec3": [[0.43, 0.62, 0.65], [0.44, 0.81, 0.65]]},
   "start_place": {"vec3": [[70.7, -1.0, -18.4], [80.4, 41.0, -24.0]]}, "spin": {"vec3": [[2.4, -3.4, 0.1], [0.5, -2.8, 0.2]]},
   "lift": {"f32": [5.2, 7.0]}, "arrive": {"i32": [-137934, -137286]}},
  "operators": [{"name": "fly", "operator": "arrival", "set": {"land": "tower.hit", "flight": 0.62, "power": 2.2}}]}}
```

What happens for sample 3 of frame 40:

1. `state_at` gives the camera; `sample_tick` the moment, tick 80,750 at half open shutter. No earlier frame is needed.
2. `arrival` runs on the card for each row that has not landed: `PieceRest` and start in, `PieceNow` out. Stone 0 arrives at 192,000 - 137,934 = 54,066, so it has landed.
3. `landed_rows` says how many rows lie in the second structure. The others become instances and are built.
4. `trace` answers with a `Hit`. A flying stone's pattern point is the same as in the wall.
5. `shade` asks the material at pattern point plus offset. The sample is added.

When a new voice take moves `tower.hit`, all stones land later without a change in the scene. To let the tower collapse, only the node `fly` is replaced by one that reads a cache.

| The owner's need (`docs/BRIEF.md`) | Served by |
|---|---|
| 1. Scripted motion, 3,000 to 1 million | `Operator`, `arrival`, `landed_rows`; pure functions of the tick |
| 2. Millions of points | `PointRest`, `PointNow`, splats, sums in whole numbers |
| 3. Attributes and fields | `Table`, columns of the film, `Graph`, `film_distance` |
| 4. Simulation with history | `rendom-cache`; any frame read alone |
| 5. Pieces and fields in one world | one `Hit`, one `trace`, one `blocked` for both |

## 12. Dependencies and licences

All allow commercial use. The table names what our crates ask for themselves; what these bring along is under MIT, Apache-2.0, BSD, ISC, Zlib, 0BSD, Unlicense or Unicode-3.0 (`cargo tree --workspace -e all --format "{p} {l}"`).

| Library | Used by | Licence |
|---|---|---|
| serde, serde_json | all with text | MIT or Apache-2.0 |
| bytemuck | core, motion, gpu, graph | Zlib, Apache-2.0 or MIT |
| sha2 0.10 | core, shader, gpu (tests) | MIT or Apache-2.0 |
| ash 0.38 | gpu | MIT or Apache-2.0 |
| cc | shader, for building | MIT or Apache-2.0 |
| half, thiserror | image, output | MIT or Apache-2.0 |
| exr | output | BSD-3-Clause |
| png, crossbeam-channel, tempfile | output, check | MIT or Apache-2.0 |
| Slang 2026.24.2, a tool, not in the repository | shader | Apache-2.0 with LLVM exception |

Foreign code: the mixing step of the random numbers follows the finalizer of MurmurHash3 (aappleby/smhasher, public domain), noted in both files.
