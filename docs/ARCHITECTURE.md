# Architecture of RENDOM

How the crates divide the work and talk to each other. Read it as a whole before you write in any crate.

**What counts.** The types in the code; this text explains them. `rendom-core`, `tests/fixtures/` and this file change only through Lovelace, because everybody builds on them. If a border does not fit your work, send Lovelace a proposal; do not repair it silently.

## 1. The crates

Dependencies point one way. `rendom-core/tests/borders.rs` compares this list with every `Cargo.toml` and fails when a crate uses one that is not listed. Tests and examples may use more (`[dev-dependencies]`).

```text dependencies
rendom-core:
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
rendom-geometry: rendom-core rendom-gpu rendom-shader rendom-graph rendom-shading rendom-kit rendom-mesh
rendom-look: rendom-core rendom-scene rendom-gpu rendom-shader rendom-graph rendom-shading
rendom-dust: rendom-core rendom-gpu rendom-shader rendom-graph
rendom-sim: rendom-core rendom-scene rendom-motion rendom-cache rendom-gpu rendom-shader rendom-graph
rendom-render: rendom-core rendom-kit rendom-scene rendom-motion rendom-cache rendom-sim rendom-geometry rendom-letters rendom-mesh rendom-look rendom-dust rendom-gpu rendom-shader rendom-graph rendom-image rendom-output
rendom-cli: rendom-core rendom-files rendom-form rendom-scene rendom-motion rendom-cache rendom-sim rendom-layout rendom-parts rendom-kit rendom-letters rendom-mesh rendom-clock rendom-store rendom-sheet rendom-render rendom-gpu rendom-shader rendom-shading rendom-look rendom-graph rendom-image rendom-output rendom-check rendom-jobs
```

| Crate | Owns | Does not own | Main public types | Error codes |
|---|---|---|---|---|
| `core` | shared words: names, time, camera, attributes, records of piece, point and hit, random numbers, digest, knobs, errors; the same in `slang/` | anything that acts | `Name`, `Tick`, `FilmTime`, `Table`, `PieceRest`, `PieceNow`, `Ray`, `Hit`, `Knob`, `Error` | `name.` `clock.` `attribute.` `digest.` `knob.` |
| `files` | moving a finished file onto its final name, patient with other programs | anything else | `replace` | - |
| `motion` | operators: declaration, graph, processor version, Slang | ray structures, drawing | `Operator`, `Graph`, `Motion`, `pieces_at`, `card::Mover`, `copy_to_points` | `operator.` |
| `scene` | objects, groups, shots, state at a time | relations, revisions, quality | `Scene`, `FrameState`, `state_at` | `scene.` |
| `cache` | file format, writer and reader of a bake | simulation | `Reader`, `Writer`, `Header` | `cache.` |
| `sim` | pieces that fall and collide: the plan read from a scene, the solver (feature `solver`), the store beside the scene, and whether it belongs to it | drawing | `open`, `Baked`, `bake`, `Distances` | `bake.` `cache.` |
| `geometry` * | ray structures, marching, hits, data layers | how pieces move, light | its passes | `geometry.` |
| `look` * | light, fog, water, sampling plan, post in the frame | materials as such (`shading`) | its passes | `look.` |
| `dust` * | drawing points, after the tower | how points move | its passes | `dust.` |
| `render` | joins the passes of a frame, reads back; quality, identity of a frame | files, queue | `Quality`, `FrameInputs` | `quality.` `render.` |
| `layout` * | relations, solver, size classes, check, probe, camera by intent | the plain types | text to `Scene` | `size.` `place.` `block.` `scale.` `camera.` `probe.` |
| `clock` | `clock.json`; hands out `FilmTime` | the type `Tick` | `Clock` | `clock.` |
| `kit` | whole shapes by name: distance functions on the card with plain versions, and their values | looks, how a ray meets them (`geometry`) | `Shape`, `shapes` | `shape.` `knob.` |
| `form` | a distance function as triangles: sharp edges, few triangles, a measured error, the `.glb` | how a function is asked (`render::field`), how a mesh is drawn | `Form`, `bake`, `Baked`, `write_glb` | `form.` |
| `parts` * | parts, repeats, tables that know when they are old; unfolds them into plain objects | the solver | functions | `part.` `table.` |
| `letters` * | font and text to distance layer, paths and points; how a layer is read; are words cut off or too weak | how a ray meets them | functions | `letters.` |
| `mesh` | triangles from glTF files: places, normals, uv, parts, colours, pictures, in our axes; what of a file is not drawn | how a ray meets them (`geometry`), which look a part has | `Mesh`, `Bytes`, `digest` | `mesh.` |
| `store` | revisions, undo, dry run, variants on plain JSON | what the JSON means | `SceneStore` | `scene.` `store.` `variant.` |
| `sheet` | contact sheets, scale sheet, comparison, `clip.json` | drawing the frames | functions | `sheet.` `compare.` |
| `cli` | words to calls, answers to JSON | any calculation | program `rendom` | `cli.` |

\* Not there yet; its worker creates it. The others are in section 9.

- **The program stands alone.** Everything of the source tree that it reads at run time lies in it. The engine's Slang files are put there by `rendom-shader/build.rs` and are called `<rendom>/look/surface.slang` for `crates/rendom-look/slang/surface.slang`, in search paths, errors and caches. `RENDOM_SHADERS=<working tree>` takes them from that tree instead, so a changed shader needs no new build; `rendom doctor` says which source is in use (`engine_shaders`). Identities are the same either way. A crate with a new folder `slang/` is entered in `build.rs`; a test reminds of it. `rendom-cli/tests/alone.rs` fails when a path of the source tree stands in the program.
- **Slang itself** is two libraries, `slang-2026.24.2/bin/slang-compiler.dll` and `slang-glslang.dll` there. They are looked for in `RENDOM_TOOLS`, then beside the program, then where they were when it was built. `py tools/pack.py <new folder>` makes a folder from which the program runs, and prints its files, sizes and licences.
- **A `static` of a shader without a first value starts at 0** where a read before a write cannot be ruled out, as HLSL promises. Slang leaves it unset, and then it holds what another shader left in the register: a film's function that read one gave another pixel in one of six runs. `rendom-shader/src/statics.rs` follows every way through the finished program and adds the 0 only to non-array statics that may be read early; arrays (and structs containing one) get no 0 (zeroing them cost minutes to start and a tenth of the frame) and raise a `shader.unset_static` warning when read where nothing reachable writes to them. A program with nothing to zero stays word for word; when rewritten, `Shader::hash` hashes the rewritten SPIR-V.
- **Large tables of constants** in a shader (`static const` arrays of 32 bit numbers, from 1,024 bytes, read by an index) leave the program: `rendom-shader/src/tables.rs` puts the same bits into a buffer, `Shader::tables`, and the kernel binds it by itself. As constants the card writes the whole table again for each number that is read: 42 kB of them made a reading over a hundred times slower, and a ray's way through such a field lost the card. The numbers count in `Shader::hash`. A shader without such a table keeps its program word for word.
- Tests of core, motion, scene, cache, layout, clock, store and sheet need neither card nor Slang tools. Therefore the card part of `rendom-motion` sits behind its feature `gpu`, which `rendom-render` switches on.
- `rendom-scene` does not depend on `rendom-render`, so it cannot know how well a frame is drawn.
- One device per process. **No lock lets only one process use the card.**

## 2. Conventions

- **Space.** Metres. Z up, X right in the picture, the camera looks towards +Y. Right-handed: X × Y = Z.
- **Turns.** Unit quaternion `[x, y, z, w]`, from the thing's own axes to the world, positive counterclockwise seen from the tip of the axis. `yaw` in the scene text is in degrees around Z.
- **Size** is always full width, depth and height, never half.
- **Colour.** Linear, Rec.709 primaries, everywhere up to the tone curve. PNG is written as sRGB, video as BT.709.
- **Light.** A white matte surface that faces a light of colour 1 shows exactly 1. The colour of a light is what arrives at the hit, after falloff. `direction` of a `light.key` points **to** the light.
- **Picture.** x from 0 left to 1 right, y from 0 top to 1 bottom. `Camera::direction`, `Camera::screen` and `Camera::frame` (the same for shaders) are the only definitions. `shift` slides the picture sideways and up, in shares of its height, without turning the camera: walls stay upright.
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

**1. Name and id.** `Name` is lower case with dots: `tower.hit`. Objects and groups share one set of names. The engine names the members of parts and repeats with one stroke, `west_tower/roof`, `tower/3`; a scene text may not hold such a name for an object or group (`scene.stroke_name`), an unfolded `Scene` may. In shaders the stroke is `_part_`: `OBJECT_TOWER_part_3`. `Name::object_id()` is calculated from the name alone, so adding or moving other objects changes no id; 0 is the background. Two names with one number are refused (`scene.id_twice`). Each piece carries `object` and its own `id` within the object.

**2. Size.** `Object` has `size`, `class` and `size_reason`; `Group` has `scale`. They are carried here and judged only in `rendom-layout`.

**3. Time.** `Tick(i64)`, 48,000 per second. `FrameRate` is a fraction. `frame_to_tick` rounds up; `tick_to_frame` gives the first frame at or after a tick, and an event belongs to this frame. Nobody writes his own. `FilmTime` holds rate, end and `Strikes` (name to tick). `When` is a time as written in a scene: `"tower.hit+0.2"` or plain seconds. The scene never holds a finished time of a strike.

**4. State at a time.** `state_at(&Scene, &Strikes, Tick) -> FrameState`: camera, the world box of every named object, and the values of all tracks. Pure, no card. A solid object is followed in flight. A thing of many pieces has the box it is built up to, at every moment. While an operator of the film moves a solid object, its place is known only on the card: `state_at` still answers, and only `ObjectState::space()` of this object gives `operator.no_cpu_version`.

**5. Quality** (`rendom-render`) has six fields: `size`, `samples`, `half_size` (names of passes), `denoise`, `file`, `way`. Preview and final are one path (`Way::Full`); nothing may ask which one is drawn. The only other way is clay, and raw, which is clay with `bands` and one shadow (`clay.rs`): movement and ray structures of the first, none of its looks, light, memory or bakes, and shaders that are the same for every film. A distance function of the film stands in one of its own, once. Proof: `git grep -nE '"(clay|draft|final)"' -- 'crates/*/src/*' ':!crates/rendom-render/src/quality.rs'` finds nothing; a test in `rendom-render` runs the same search. The sample counts there are first values for the tower proof to set.

## 4. Pieces, points and their attributes

`Table` is the one data model: named, typed columns, one row per element. Types: `u32`, `i32`, `f32`, `vec3`, `vec4`, `turn`.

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
| `shape` | u32 | 0: a box; n: the n-th of the list `shapes` of the object, from 1 | a box |

- All of these are **static**. An operator writes only `place`, `turn`, `size` (points: `place`, `radius`) and attributes of the film. A declaration that wants to write a static one is refused (`operator.writes_static`).
- **Shapes.** `Build::Pieces` may hold a list `shapes` of small convex bodies (`rendom_core::Shape`): at most 32 faces, before bevels, each an outward direction and a distance. The list belongs to the object, so parts carry it along; equal shapes are stored once on the card. In a scene text a stone of the mason stands there by name and knobs, `{"stone": "corbel", "round": 0.8}` (`rendom guide list stones`); `rendom-parts` writes its faces before the scene is read. Refused are `shape.open`, `shape.not_convex` (from triangles), `shape.no_volume`, `shape.too_many_faces`, `shape.cut`, `shape.unknown`. **Cut faces:** `cut: [2, 5]` names faces, counted from 0, along which a part was cut from a larger stone. They stay flat, without relief, bevel or chip, and the relief of the outside runs on over the seam, so parts that lie together show no joint until they move. For that the parts need the same seed, stone and pattern point, and `of`: `{"shape": 0, "place": [..], "size": [..]}` names the whole stone, by its number in the list or 0 for a plain box, where in it the part lies, and its full size. A part is drawn as its whole, cut by the fresh planes, so bevels, chips and relief of the outside do not change when a stone breaks. Wrong ones: `shape.whole`. No record on the card grows: the number lies in a buffer of its own, and only when a film has shapes.
- **Meshes.** `Build::Mesh` is one thing of triangles from a glTF file: `"build": {"kind": "mesh", "file": "meshes/oak.glb", "digest": "<sha256>"}`; `extra` and `operators` as for a solid. `rendom-mesh` reads it: nodes unfolded, normals turned by the cofactors (right when uneven or mirrored), Y up and front +Z of the file become Z up and front -Y. It fills the box of the object, so its unit does not matter; `rendom scene mesh add` writes a `size` with its proportions. The digest is that of a `.glb`; for a `.gltf` it covers all files it names. For everybody but trace and shadow the thing is its box: solver, layout, motion, bake. On the card each different file is one compacted ray structure over the box from -1 to 1 (`Meshes` in `rendom-geometry`), each thing or copy one instance; the triangles are opaque and no shader is asked. In the mask of an instance boxes and shapes have the low four bits, meshes the high four, so a query for one passes by the other. A film without meshes is compiled without a line of this. A hit gives the normal between the corners, turned to the ray (a mesh has no inside, so nothing ever `leaves` it), and a place on the round surface before the flat triangle, so no facet stands in its own shadow. The colours of its corners (`COLOR_0`, linear light) multiply that of the look, as the column `colour` does. **Without `look`** a mesh is drawn as its file says, by the look `mesh_colours` of the kind `material.mesh`: base colour, roughness, metal, glow and their pictures by uv; a scene that describes `mesh_colours` changes `tint`, `roughness`, `glow` and `snow` for all of them. Any other look replaces all of that. `"parts": {"leaves": "leaf"}` gives a look to some parts, by the name of a node, of a material or `node/material` in small letters (`Object::looks` names all looks of a thing). `Hit` knows nothing of this: when a look asks (`rendom_look::asks_for_skins`), `trace` also writes `skins`, for each ray the triangle and its shares, and `mesh_skin.slang` finds part, uv and material from them. Pictures have their smaller versions, chosen by what a pixel covers. **Cut out by a picture** (alpha `MASK`; `BLEND` counts as cut at one half): the reader asks the picture once for each triangle. Those wholly there become solid, empty ones go, and only those with an edge in them (`Part::cut`) are a second, not opaque part of the structure, where `cutThere` in world.slang asks the picture. Near by it has a sharp edge; where a dot is smaller than a pixel it holds so many of the rays as the share that is covered, the same for eye and light. **A form that changes** is a file with one node and mesh for each moment, in the order of time, and in `asset.extras` `{"rendom": {"ticks": [0, 2000], "box": [low, high]}}`: ticks from the start of the film, the box around all moments in our axes. The scene repeats the `ticks` (`mesh add` writes them), so whoever asks whether a frame is old, light may be kept or a thing has landed needs no file. The last form whose tick is not after the moment stands there; each lies on the card with a structure of its own. In a model a mesh is the only thing. Not read, but named by `rendom scene mesh show`: motions, cameras, lamps, points and lines; a skeleton stands as the file leaves it. Refused: `mesh.file`, `mesh.digest`, `mesh.packed`, `mesh.picture`, `mesh.numbers`, `mesh.glass`, `mesh.part`, `mesh.ticks`, `mesh.too_many`, in models `model.mesh`.
- **Named fields.** `Build::Field` with `shape` is one thing with a distance function by name: one of `rendom-kit` (`rendom guide list shapes`) or one the film declares in `film.shapes` (`name`, `about`, `file`, `values`). `set` gives values by name, `seed` another one of its kind, `operators` move it like a solid. A track `<object>.<value>` moves a value; the order is track, `set`, default (`Scene::shape_of`). `float round_tower(float3 place, RoundTowerIn my)` gets metres from the middle of the box, `my.size`, `my.seed` and the values, and promises metres to the surface, below 0 inside, **never more than the truth**. `rendom-kit/tests/shapes.rs` tries that promise at random places with extreme values. A shape may read **layers of numbers**: it declares their names in `layers`, the object gives a file for each, `"layers": {"sheet": {"file": "layers/sheet.exr", "digest": "<sha256>"}}`. In the function `my.sheet.at(uv)` is their four numbers, evenly between the cells; (0, 0) is the lower left corner. Readable are the first layer of an `.exr` with floats, up to four channels, and `.rdl`, where uv covers the ink and `my.sheet.rest.wide` is its width in metres. Without `shape` a field is a part of `film_distance`, as before. For everybody but trace and shadow the thing is its box: solver, layout, `follow`, `scatter`. Refused: `shape.none`, `shape.file`, `shape.name`, `shape.value`, `shape.layer`, and in models `model.build`.
- **Where shapes lie.** In the scene, or in the table file as `shapes` beside the columns (`TableFile::shapes`; in `.rtab` a block behind the last column, `TableShapes`), covered by its digest. The scene then names only the file. Loading puts both in the same place, so everything after it, the identity of frames as well, sees no difference. Both at once is `table.shapes_twice`. `table break` always writes them into the file: 34,000 parts are 20 MB as text of a scene, written anew with every revision.
- **Copies.** `Scene::models` maps a name to a list of objects that are drawn only as copies; they stand around the zero of the model. `Build::Copies { of, table, operators }` sets them: one row for each copy, `id` and `rest_place` (where the model's zero stands) needed, further `variant` (which of `of`, from 0), `scale` (one number), `lean` (`[x, y, 0]`: metres sideways for each metre of height), `rest_turn`, `seed`, `colour`, `pattern_offset`, `group`, `birth` and the columns of its operators. For everybody else a copy is an ordinary piece as large as the box round its model, so operators, birth and landing need no other rule. A body in it takes seed and id from copy and body together, its colour is the product of both, and its pattern stays in metres: a larger copy shows more stone and no larger grain. A lean pushes the points of a body sideways; from about 0.5 on (12 % longer) one sees that, and the check warns (`copies.leans_far`). Models hold solids and pieces, with shapes of their own if they have some, that do not move by themselves: refused are `model.empty`, `model.moves`, `model.pane`, `model.points`, `model.seen`, `model.copies`, `model.build`, and for the table `copies.variant`, `copies.scale`, `copies.lean`, `copies.of_the_model`. `table apart` writes copies out as pieces that take their place at a moment; then every motion and the simulation work on them. Copies themselves cannot be simulated (`simulate.copies`), and the kept light (`bake`) leaves them out: they are lit anew in each frame.
- Points have the same, without size, turn and anchor, but with `rest_radius`. The column `full_size` tells pieces from points.
- The check refuses a `turn` whose length is not 1 (`attribute.no_turn`); four decimals are exact enough.
- **Object space.** In a scene or external table file, every `vec3` column whose name ends in `_place` (except `anchor_place`) is a place in the object's own unturned space, and every `turn` column whose name ends in `_turn` (except `anchor_turn`) is a turn in it — covering `rest_place`, `start_place`, `swap_place`, `rest_turn`, `swap_turn`, and any custom film columns following the rule. `Object::pieces()` and `Object::points()` add `at` and `yaw` once on the processor, so moving or turning an object carries every piece, point and flight along; `lift` stays upright, and `anchor_place`, `anchor_turn` and `pattern_offset` stay in the piece's own space. Motion, geometry and the card always receive places in the world.
- **External tables.** `table` of pieces or points may be inline or `{"file": "tables/tower_wall.<digest8>.json", "digest": "<sha256>"}` (schema `rendom.table/1`, holding `maker` and `columns`). `Scene::load` loads them through a caller-provided reader and checks `digest` when present.
- **A film adds a value** by adding a column with a new name. It goes to the card as its own buffer without gaps, with the row as index.
- **A look reads it** by its name: in `film_surface`, `import names;` gives `piece_heat(hit)` for `heat`, in the type of the value, whether it stands in the table or an operator of the film writes it for each time sample. 0 where there is none: on a field, a plane, or a piece without it. `Hit` carries nothing of it. A name with two types in one film has no function. `rendom-render/src/values.rs` makes the buffers. Columns that only tell an operator of the engine how to move, such as `spin`, are not offered.
- **"It rests" has two meanings.** `Motion::landed` speaks of places. `Motion::still` also says that no operator writes a value of the film there: a stone that lies still may go on cooling. Whoever keeps light, a bake or a picture asks `still`.
- **The row on the card** counts through the pieces of all objects, joined in the order of the **names** of the objects (`Scene::by_name`), and so are planes, lamps and points; columns of a film are joined in the same order. So a picture depends on what is in the scene and not on the order of the text. A new name may change by a hair which of two touching faces is met, and the noise of lamps. `pieces_at` answers for one object and counts from 0.
- **Order.** Rows of pieces are sorted by `arrive`, so the landed ones are always the first so many: `Motion::new(table, graph, strikes)?.landed(open, close)` counts the rows that are exactly at rest at every tick from `open` to `close`. The row is therefore not a name. Whatever has to stay the same from frame to frame uses `id` or `seed`.
- **On the card** the built-in columns are packed: `PieceRest` (112 bytes, uploaded once), `PieceNow` (48 bytes, one per time sample), `PointRest` (48), `PointNow` (16). Size 0 means: not there. Ticks have 32 bits there, enough for twelve hours; `When::resolve` refuses a moment beyond them (`clock.outside`).

Memory from this layout, in MB of 1,000,000 bytes. The ray structures come from `docs/measurements.md`, questions 2 and 9a.

| | 3,142 stones | 100,000 pieces | 1,000,000 pieces | 2,000,000 points |
|---|---|---|---|---|
| Static record | 0.35 | 11.2 | 112 | 96 |
| Columns of the arrival (32 bytes) | 0.10 | 3.2 | 32 | - |
| State of one time sample, written over by the next | 0.15 | 4.8 | 48 | 32 |
| Instances for the ray structure (64 bytes) | 0.20 | 6.4 | 64 | - |
| Ray structures, 90 % landed, with scratch | - | 30 | 213 | - |

A million pieces and two million points together take 0.6 GB.

## 5. Patterns never stretch or swim

A block is a window into solid stone. Each piece has three values that never change: the **anchor** (a point and a turn in its own space), its **pattern offset**, and its **full size**.

- The hit gives the **pattern point**: metres from the anchor, along the pattern's axes, in the block's own unturned space. `PieceRest::pattern_point` and `patternPoint` in Slang are the one definition. A place 20 cm from the anchor always shows the same stone.
- The material gets `pattern_point + pattern_offset`. There is no UV, in no type.
- The size at a moment is `PieceNow::size`. When a block grows, it grows out of its anchor (`PieceRest::middle`): faces that touch the anchor stand still, the others move outward through the stone. **Never divide the pattern point by a size.**
- **A shape is stretched like its box.** The box around the body is the box of the piece: `full_size` and `PieceNow::size` stretch the body onto it. A slanted face turns with that; bevels and chips are laid on afterwards and stay in metres; the pattern point is never stretched, on slanted faces neither.
- **Growing along one axis** keeps the other two sizes full.
- Parts of a broken piece keep the anchor and offset of their block, expressed in their own space. That is why the anchor has a turn.
- **A distance field** gives its own pattern point: the place in the field's space at rest, in metres. The film function undoes exactly the moves and turns it has made. A plane uses the space of its object, from the object's middle.
- Pieces that swap places take their values along.
- Details finer than `pixel` (section 7) must fade out.

## 6. Operators

An operator is a **named shader function**, built in or from the film, with declared attributes and parameters (`Operator`). It is a pure function of tick, attributes and parameters. It knows no other element and no quality, and nothing of a frame drawn before. So each frame can be drawn alone.

A `Graph` is plain data: a list of nodes, each with a stable name, its operator, its inputs and its parameters. An input must stand earlier in the list, so a circle cannot be written. The last node is the result. A node view stays possible; there is no compiler for expressions.

- `Operator::check` and `Graph::check` name all mistakes at once.
- **Knobs.** `Knob` (core) is the one form for a value an author may turn, in materials, operators, lights and brushes: name, unit, range, default, one sentence on what one sees, and whether it is fine tuning. Each parameter of an engine operator has one (`Operator::knobs`); a film may give its own. A missing value takes its default, only a moment of the film must be given; a value outside is refused with the range (`operator.parameter`). `grow` takes `axis` as `x`, `y` or `z`.
- Each engine operator has a plain version on the processor, against which the card is tested. `pieces_at` is the way in.
- `arrival` ("assemble"): a piece waits at `start_place`, flies for `flight` seconds with progress `u ^ power`, loses its `spin` on the way and stops dead at `land + arrive`. `lift` is the height of its arc. From that tick on it is at rest bit for bit.
- The others follow a node named in `inputs` and need these columns:

| Operator | Does | Columns of its own |
|---|---|---|
| `hang` | from `at` on in the air beside its rest, swaying | `hang_offset` |
| `strike` | drives all home from where they are; dead stop at `land` | - |
| `stop` | at rest from `at` on, whatever moved it | - |
| `fall` | thrown off, pulled down, lies still on `floor` | `fall_after` (ticks), `fall_speed`, `tumble` |
| `swap` | flies to another piece's place; `with_swaps` fills the columns. Who flies never counts as landed, who stays does | `swap_place`, `swap_turn` |
| `grow` | opens along one `axis` out of the anchor, full at `land + arrive` | `arrive` |
| `noise` | pushes neighbours about alike; also for points | - |
| `drift` | wind carries points through a box of air without end | `air_place` |
| `puff` | a grain is not there before its hit, then flies out, is braked, drifts, sinks and fades; `table make --builtin puffs` makes its rows from the hits of a bake | its birth, place and way |
| `sway` | wind leans copies in gusts that run over the field; the place stands still and never counts as landed | `lean`, 0 without it |
| `shatter` | shows a stone whole until `at + break_after`, from then on its parts | `part`, `break_after` |
| `follow` | leads round a surface that a piece would go through: `slide`, `stop`, `keep`, `clear` | - |
| `attract` | draws to a point, a line, a surface, or home, within `takes` seconds | `attract_place` for `own` |

- **Surfaces** for `follow` and `attract` are `ball`, `box`, `floor`, or `film`: the film's own distance function (`field.rs`, `field.slang`). `film` is known only on the card, so `pieces_at` answers `operator.no_cpu_version`. A piece keeps off by its `reach`, the half diagonal of its box: no corner goes in, and a flat stone stays a little farther away than it had to.
- **Who looks back.** `follow` with `slide` or `stop` cannot be written as a formula. It walks the way from `at` to the tick in at most 240 equal steps of `lasts / 240` and asks the nodes **before** it where the piece would be at each. It starts from the known moment `at` every time and reads no earlier frame, so a tick asked alone gives the same bits as in order. Near the surface a step is cut into up to 16 pieces that ask only the surface. It costs up to 240 times the nodes before it; one graph may hold one (`operator.follow_twice`). An operator that asks other ticks says so in `Window::looks_back`.
- **On the card** `card::Mover` (feature `gpu`) makes one shader of a whole graph and writes the asked rows into the joined `PieceNow` buffer. The first page of `card.rs` shows it, and how a film writes an operator of its own; `tests/fixtures/motion/` is an example.
- A film's operator has no plain version: `pieces_at` answers `operator.no_cpu_version`, and its pieces count as never landed until a `strike` or `stop` after it.
- Operators that **create** elements (scatter, fracture, copy to points) run once, before the film, and write a new `Table`. They may fill static attributes; those in a graph may not.
- **`scatter`** spreads points on a distance field (`on_field`) or on the outside of pieces (`on_pieces`), by number or by density. Many places are tried at random; those are kept that hold a distance to all kept before, and the distance shrinks until there are enough. A field answers for many places at once (`Distance`); the film's is asked on the card (`rendom_render::field::Field`).
- **`fracture`** cuts stones into smaller blocks or convex bodies that fill them exactly. A part keeps seed, anchor and pattern of its stone and remembers it in `block`, so pattern and paint run on; faces that the break made are named in `Shape::cut` and stay flat. With `keeps_whole` the stone itself stays in the table as `part` 0 for `shatter`. `with_burst` adds the blow. `Blow` says where it strikes: stones farther than twice its `reach` stay whole, grains grow outwards.
- What needs history is baked, see below.

### Baked cache

One file per object (`rendom-cache`; its first page describes each byte). The header says: object, digest of everything it was made from, maker, first tick, step, number of rows, columns, and place and SHA-256 of each stored frame. Columns that do not change are stored once.

- `Reader::open` reads the header only. `stored(7)` reads frame 7 and no other. `at(tick)` reads at most two and keeps the last four, so that the samples of a picture read each frame once.
- Between stored frames places and numbers go straight, turns go the shorter way at even speed, whole numbers keep the earlier value. Before the first and after the last frame the motion stands still.
- Wrong or missing bytes, a column twice, or a turn whose length is not 1: `cache.damaged`. Made from other values: `cache.outdated`. Another version: `cache.schema`. None of these gives data.
- Place and turn take 28 bytes per piece: 100,000 pieces need 2.8 MB for each stored frame. A frame that equals an earlier one takes no room.

**A simulation** is the operator `simulate`, always the last node. Up to its moment `at`, that tick included, the nodes before it move the pieces; afterwards their places come from the store. Objects whose nodes have the same name fall together. `docs/simulation.md` has the solver, the numbers and the limits.

- `rendom bake` is the only place that calculates. It writes `baked/<name>/` beside the scene: one cache for each object and second, the state at the end of each second, and last of all `bake.json`. Without that file nothing counts. Each second has a digest of all before it, so a longer simulation keeps its beginning, and a killed one goes on.
- `rendom_sim::open(scene, time, folder)` is the only place that says whether a store belongs to a scene. `Renderer::new` asks it and refuses a missing, damaged or outdated one (`cache.missing`, `cache.damaged`, `cache.outdated`); `Renderer::caches` goes into `FrameInputs::caches`.
- It depends on values at `at` and nothing else: start of each piece (place, turn, speed, spin, size, shape), what stands in the way, the knobs, `rendom_sim::SOLVER`. Times count from `at`. So camera, light, looks and a moved strike keep it.
- The card is asked once for the film's distance field (`rendom_render::field::Field`). The solver runs on the processor and gives the same bits with any number of threads.
- Beside them it writes `<object>.hits.<digest>.rtab`, a table of what hit what: `tick` from the beginning of the fall, `place`, `strength` (N s), `speed` (m/s), `stone` (the `id`). `bake.json` names it under `hits`. No frame reads it; dust and sparks are made from it.
- An operator of the film that writes only values goes on after `at` on the card (`card::Mover::values_pass`), and the stored places are put over its places.
- On the processor `Motion::with_stored` hands in the stored places; without them a moment after `at` is `operator.not_baked`. A simulated piece never counts as landed, but a pile that lies still is remembered like everything that stands.

## 7. Hits and film shaders

`Hit` (96 bytes, `hit.slang`) is the same for a piece, a plane and a field: place, distance, normal, object, pattern point, piece id, pattern offset, seed, colour, row, turn. For a field or plane, piece and row are `NO_PIECE`, the seed is the object's id and the colour white. `turn` leads from the axes of the pattern to the world (piece: its turn now with that of its anchor; plane: that of its object; field: none). **In or out:** the normal points out of the solid, so `leaves(hit, way)` (Rust: `Hit::leaves`) tells whether the ray came out of a body or into it. `Now::trace_on` goes on from known hits, through the surface or back from it, exactly at `Hit::place`: a ray meets two borders of a pane, and four of two panes that touch. That holds for pieces with a shape; a box one looks into gets the box as its shape. A pass that reads hits asks `restOf(hit.row)` for the record of the piece and `storedRow(hit.row)` for what else is stored for its body (`#include "rest.slang"`), never `rest[hit.row]`. In a film with copies a row may be a leading 1, the number of the copy and, in the last `Scene::copy_bits()` bits, that of the body; `pieceRow` gives the row that moves. A film without copies compiles the plain lines. A material asks for normal and "up" in the pattern's axes and gives its normal back in them.

**Tracing and looks are separate passes.** A pass writes `Ray` records (32 bytes), the trace pass turns them into `Hit` records, and all looks read the finished hits. The reason is the reload: one changed line costs 780 ms in one big shader, 190 ms in a pass with a quarter of the looks, 50 ms in a pass with one look (Volta, by Lovelace's message of 24 December 2026). So each film function has its own file, named in the scene, and becomes part of one pass:

| Function | File named in | Pass | Gives | Without it |
|---|---|---|---|---|
| `film_distance(place, moment)` | `film.distance` | trace, shadow | distance, object, pattern point; never more than the true distance | no field |
| `film_surface(hit, pixel, moment)` | `looks.<name>.surface` | one for each such look | `Surface`: colour, roughness, normal, metal, glow, mirror, chalk; `plainSurface(colour, roughness, normal)` fills in the rest | material of the look's kind |
| `film_light(hit, surface, view, lit, light, moment)` | `film.light` | light | light that leaves the surface, for one `Light`: way to it, index, colour | light of the engine |
| `film_air(place, moment)` | `film.air` | air | density and glow, added to the fog | fog of the engine |

- Signatures and types stand in `film.slang`. Looks, light and air never trace: **no file of theirs imports the field or the ray structures.**
- The surface pass of a look handles the hits whose object has this look, and writes `Surface`. Looks of the engine share one pass, or a few. `Surface` never leaves the card; its size is the `stride` of the buffer in `rendom_shader::Layout`.
- `pixel` is the size of a pixel at the hit in metres, over the whole way: `Camera::pixel_size(ray.travelled + hit.distance, height)`.
- **A track named `<look>.<value>`** replaces this value at every moment: `tower_pane.glow` lights the windows. It works for every value of an engine look that is one number, without a shader.
- **Panes are lights.** Each piece whose look is `material.pane` is also a small light, as bright as it looks; the scene lists none of them. Its value `cast` makes this light stronger, weaker, or 0.
- **Pictures out of files.** A look may name `picture`: one or several sources (a PNG, or a folder of numbered PNGs with `pictures.json`), each with `start`, `speed`, `fit` and `end`; of those that have begun the last one is seen. `rendom_render::pictures` reads them, makes the smaller versions and decides **in one place, from the tick at which the shutter opens**, which frame a frame of the film shows. It knows nothing of what the picture lies on. The look gets the dots of this frame only, as one buffer, and `slang/pictures.slang` reads a patch of it as large as a pixel. `material.screen` is the first that uses it: the picture lies on the front (`-y`) of the box around all pieces that share an anchor, else of the object; parts take their piece along. Its light runs backwards through the tone curve of the finish, so the finish shows the colours of the source; in a film with a screen `fade_colour` is 0 and `saturation` 1 unless the finish names them, because no light undoes those two.
- **A screen is a lamp of cells.** Its front is cut into about 96 cells of one size, those of a broken one lie on its parts. Each is a lamp as the panes are, one-sided, with the mean light of its part of the picture in this frame, read on the card from the same dots by the same function as the eye's. So colour and place of its light follow the picture, a hard cut changes both in one frame, and nothing about it is stored. Its value `cast` weighs it. Smooth things show the picture itself. The screen of a plane, of a model and one that light passes by (`casts`) are no lamps; their glow is found by chance.
- `rendom-render` writes a small module `names` for each film; a film function says `import names;`. `OBJECT_BALL` is the id of the object `ball`. `VALUE_WINDOW_LIGHT` for a track and `LOOK_ROUGHNESS` for a value of the look at hand are **places** in one small buffer: `filmValue(VALUE_WINDOW_LIGHT)`, `filmValue3(LOOK_COLOUR)`. So a new value needs no compile. The fixture writes the number of its ball itself.
- The first frame brings simple passes; geometry and look replace them. The buffers between them are the border:

| Pass | From | Reads | Writes |
|---|---|---|---|
| `trace` | geometry | `Ray` per pixel | `Hit` per pixel |
| `shadow` | geometry | a list of `Ray` and their number | one `uint` per ray: 1 free, 0 blocked |
| `camera` | look | camera, sample | `Ray` |
| `surface.<look>` | look | `Hit`, `Ray` | `Surface` |
| `ask` | look | `Hit`, `Ray`, lights, sample | the list of shadow rays |
| `light` | look | `Hit`, `Surface`, `Ray`, answers of `shadow` | light of the sample: `float3` per pixel, 12 bytes, linear; and the next `Ray` for a reflection |
| `air` | look | `Ray`, `Hit`, answers of `shadow` | light of the sample; runs before `light` on each part of the way, because fog also lies before a mirror image |

- **Shadow rays.** `shadow` knows neither pixels nor lights: it answers a list. `ask` also moves the start off the surface along the normal, by a way that grows with `pixel`: 2 mm are too little at 170 m and too much beside the lens. `ask` gives each pixel a fixed number of places in it. First value: 4 for each pixel and sample, for the key light, the rim light, one small light, and one point in the fog towards the spot. The small light is chosen anew for each sample by the random numbers of section 8 and weighted by its share, so hundreds of windows cost one ray. An unused place holds a ray of length 0; its answer is 1. Every ray, also one for a shadow, carries in `travelled` the way from the camera to its start: the geometry chooses the fineness of its relief by it. `rendom-look` owns the number of places. `film_light` is called once for each light.
- **Materials and lights** are named blocks of numbers in the scene (`looks`: kind and values). `rendom-look` knows the kinds, their units and defaults, refuses unknown ones, and puts them into a buffer. So a new value needs no compile.
- Shaders compile on another thread. The old pipeline stays in use until the new one is ready.

## 8. One frame

```text
FrameState -> for each sample: move -> build -> camera
                -> (trace -> surface.* -> ask -> shadow -> air -> light) again for each reflection
                -> points -> add
           -> divide -> half size up, denoise -> post -> read back -> writer
```

**Samples.** Each sample has its own moment in the shutter, one ray per pixel and its own place on the lens. `sample_tick(open, length, sample)` gives the moment. The shutter opens at the frame's tick, sample 0 is that very moment, and the camera and all pieces are asked for each moment anew. If a cut (`FrameState::shot_end`) lies inside the shutter, `length` ends there. Sample 5 is the same at any count, so a draft uses the first samples of the final.

**Random numbers.** `random::of_sample(film seed, frame, pixel, sample, dimension)`, and `of_element(seed, dimension)` for what belongs to a piece. No other source, no state. Dimensions 0 to 3 are taken (pixel, lens); from 4 on `rendom-look` shares them out in one list. Evenly spread sequences are built on top of these.

**Adding up.** Samples are added in the order 0, 1, 2 ... in 32 bit floats, never split over processes. Where several threads add to one pixel, they add whole numbers (`docs/measurements.md`, question 8).

**Pieces in ray structures.** Instances of one unit box, rebuilt for each sample. Landed pieces lie in a second structure that is rebuilt only when `Motion::landed(open, close)`, asked with the first and last moment of the shutter, has changed. Each instance carries its row in 24 bits. A piece may have bevels and chips by its seed, always inside its box.

**Named fields** use the same instances, too: a ray that enters the box walks along the distance function of its kind (`forms.slang`, `body.slang`). Only the set of kinds a film uses is part of the shader text, so moving, turning, resizing and changing a value compile nothing; kind, seed, first value and first layer of each thing lie in a buffer, equal grids once in another, the values in a second one that is written for each sample when a track moves one. A film without named fields has the shader text it had.

**Shapes** use the same instances: only a ray that enters the box of such a piece asks for the planes of its body, in the trace itself (`shape.slang`). Each edge may add one plane and each corner one, by the seed: a box as a shape has 6 + 12 + 8, the largest body 182. So bevels are real for every ray, also one that comes out; near the camera the relief of the stone lies on top. The engine decides by the size of a pixel, for each ray and each piece: facets and grain finer than a pixel are asked as the plain bevelled body, and the look draws them as shade; a chip stays shape as long as it is larger than a pixel. Both fade from two pixels to one, so nothing jumps when the camera comes near. A film without shapes is compiled without these lines.

**Copies.** A model is one ray structure, twelve triangles for each body, built once before the film (a body with a shape has them in a second part that is not opaque, and the trace asks for its planes); a copy is one instance of it. When an operator writes `lean` (the wind, `sway`), one short pass for each sample writes the list of copies anew with the lean of this moment (`lean.slang`); all shaders after it read that list as they read the one at rest. **Such a copy moves although its place does not:** `Motion::still` and `Motion::standing` say so, and whoever keeps light asks them. So a million blades in 5,000 tufts cost memory for the tufts and a few hundred blades, and the structure of a sample is built over the copies only.

**Points** are drawn as splats against the depth of the same sample, by `rendom-dust`, after the tower. Each point is lit once per frame with one shadow ray. Its light is added in whole numbers. `rendom-render/src/points.rs` is the slot, so `rendom-dust` needs no file of others. Known limits: points are missing in water reflections and in glass, and they only add light. A second splat pass through the mirrored camera, and a few larger points in the ray structure, stay possible; neither is built now.

**Overlap.** Frame 2 is drawn while frame 1 is read back and written. `Runner::start` returns at once, `finish` gives the pixels, the writer runs on its own threads. A frame counts as done only when its file has its final name.

**Layers.** The formats are those of `rendom-image`:

| Layer | Format | Content |
|---|---|---|
| `color` | PNG `Rgb8` or `Rgb16`, `Srgb`; EXR `Rgb16F`, `LinearSrgb` | the picture; EXR before tone curve and grain |
| `depth` | `R32F` | metres along the view axis, sample 0; background 0 |
| `normals` | `Rgb16F` | in the world, sample 0 |
| `motion` | `Rg16F` | way to the next frame in pixels, x right, y down |
| `ids` | `Rg32U` | object id and piece id, sample 0; background 0, 0 |
| `mask.<name>` | `R16F` | covered share by an object or group, all samples |

**Identity.** `FrameInputs::identities(frames)` gives the queue a SHA-256 for each frame, over the **values the frame is calculated from** while its shutter is open, never over the text of the scene (`rendom-render/src/uses.rs`). The rule is never wrongly current: in doubt a value counts, and "used" is enough, "seen" is not asked. The engine is named by `rendom_render::ENGINE`, a digest of its source, not of a program; so two machines with one source find each other's frames good. The digest covers the crates that decide pixels: their Rust and C++ source, shaders, build scripts, dependencies, and the versions of the libraries they use. `rendom-render/build/drawing.rs` is the one list of them, and of the crates that decide none (commands, guide, store, queue, clock, sheets, checks); a new crate must be put on one of the two, or `rendom-render/tests/drawing.rs` fails. A comment in a drawing crate counts as a change; the version of the Rust compiler does not. For the same reason every path in a scene is relative to it, with `/`, and spelled as the file is (`scene.path`). `rendom-jobs` gets its 32 bytes and behind them the name of the engine, so `render`, `render --dry-run` and `job status` can say how many frames another version of the engine has drawn. To finish a film as it was begun, keep the program that began it (`tools/pack.py`); `rendom doctor` names the version of a program. Driver and card are written beside the frame, not into the identity.

- **In every frame:** number, ticks and samples; seed, quality, all shader files, engine, way of tracing; camera and tracks at each sample; the looks `light.*`, `air.*`, `picture.*` and `material.pane` (a window is a lamp); the last pass; planes and fields; kind and shader of every material in use; number, shapes and `casts` of the pieces of every object.
- **From the birth of its first piece on:** the rest of an object: its records, the values of its pieces that a look may read, `seen`, name and material.
- **A picture out of a file** by the content of the one frame it shows, and its `fit`: neither its path nor how it was chosen (`start`, `speed`, `end`) counts. The renderer compares what it reads with that content (`picture.changed`), and the memory of light and the bake have it in their keys. While something runs there is no bake.
- **A stored simulation** (`rendom_sim::Bake`) from the first sample behind its moment `at` on, and the moment itself until its end. So a crash that is moved leaves the frames before it current, and those in which the pile lies in both films.
- **Only while it does something:** each step of a motion. `rendom_motion::uses` asks for each row and step whether it waits, moves or lies, in whole ticks; moments count only for a step that moves a row in this shutter. An object whose operators write a value of the film always counts as moving. It never compares places, because two motions that round to one place here need not do so on the card. A new operator counts as moving from `Window::from` to `Window::rest`, until it says when it `waits` and is `done`.
- **Shaders of the film** can reach what lies in the same buffers. In a frame with a light, air, last pass, operator or visible surface of the film every object and look counts, there or not. A field may answer with any object, so with one all materials count.

So a moved strike makes only those frames outdated in which something stands elsewhere, and words such as `class`, `size_reason`, `groups` and the order of the objects none. `Scene`, `Object`, `Build`, `Film`, `Look` and `FrameState` are taken apart there without `..`: a new field does not compile before somebody says who uses it. `FrameInputs::film()` and `identity()` are coarser, over the whole scene; the memory of light and the bake use them inside one process. `job.json` lists the shader files, so `--dry-run` and `job status` calculate the same without the card.

**Errors.** `Error` has `code`, `message`, `next`, and `file` and `line` where they apply; `more` holds further failures of the same run. **Codes are lower case with a dot: `scene.unknown_name`.** One exception on standard output: `rendom` alone, `guide` and `help` print plain text, and the envelope with `--json`. `Envelope` writes `{ok, command, data, next}` or `{ok: false, command, error}`. Exit codes: 0 good, 2 usage, 3 not found, 4 conflict, 5 engine, 6 refused by a check. Crates without `rendom-core` have their own error types with code, message and next step; `rendom-render` and `rendom-cli` translate them, each in one file.

**Reference pictures.** Approved PNGs live in `tests/references/`: at most 4 MB each and 20 MB together, small crops preferred, only after Lovelace has accepted them. All other renders stay in `out/`.

### Time budget for the tower

Medians from `docs/measurements.md`, section 2 (3,000 boxes, instances with fast build, 8 and 16 samples) and question 9a (90 % landed). **It is a bare scene at 1080x1920 with one shadow and one reflection ray, without our light, fog and materials.** The tower proof brings their numbers.

| Pass | 3,000 boxes, per sample | 100,000, 90 % landed | 1,000,000, 90 % landed |
|---|---|---|---|
| move | under 0.01 ms | 0.006 ms | 0.040 ms |
| build | 0.133 ms | 0.149 ms | 0.273 ms |
| trace with field, one shadow, one reflection | 0.90 ms | 0.636 ms | 0.358 ms |
| **Frame** | 16.6 ms (16 samples) | 6.4 ms (8 samples) | 5.4 ms (8 samples) |

Do not compare columns: with more pieces, near stones cover the view. A pass above twice its budget is explained in the report.

## 9. Crates that exist

As they are on main.

| Crate | What you call | Not there yet |
|---|---|---|
| `rendom-gpu` | `Device` (one per process), `Kernel`, `Buffer`, `Image`, `Accel`, `Instance` (64 bytes), `unit_box`, `scene_accel` | - |
| `rendom-graph` | `Graph`: `pass(...).read().write().update().constants().threads()`, `build_scene`, `read_back`; `Runner`: `start`, `finish`; `Finished` with pixels and `Report` (time per pass); `Kernels::reload` between frames, keeps the last good version | compiling on another thread |
| `rendom-shader` | `Compiler::compile(&ShaderSource)`, `Error` with file, line, column; cache on disk; `Watched` | - |
| `rendom-image` | `Image`, `Layer`, `Frame`, `FrameMetadata` (tick, frame rate as fraction) | - |
| `rendom-output` | `FrameWriter::submit(FrameWriteJob)`, `write_png`, `write_exr`, `VideoEncoder` | - |
| `rendom-check` | functions on images and folders, each gives a `CheckResult`; strikes come in as a list of ticks | more checks for damaged regions |
| `rendom-jobs` | `JobQueue::open_with_verify` (asks whether a recorded result is still there), `claim` gives a `FrameTicket`; several may be under way, `finish` it after the file is written; `FrameSpec` with number and identity; `JobMode` full or gentle | - |
| `rendom-store` | `SceneStore`: revisions, dry run, undo, variants; `SceneHook` for a check before writing | - |
| `rendom-clock` | `Clock`: lines, words, strikes, retakes, SRT; gives `FilmTime` | - |
| `rendom-sheet` | `build_contact_sheet`, `build_strike_sheet`, `build_scale_sheet`, `build_variant_sheet`, `compare_images`, `ClipMetadata` | - |
| `rendom-shading` | empty | all |
| `rendom-render` | `Renderer::new(gpu, film, quality)`, `start(frame)`, `finish` gives a `Frame` (`color` linear, `ids`, `depth`) and the times; check it, then `for_file`; `shaders()` for `FrameInputs`. `parts.rs`: the borders `Mover`, `Geometry`, `Look`, and `Parts::simple`, the one place where each is plugged in | reflections, air, points, half size, denoising, tone curve, layers `normals`, `motion`, `mask`; geometry and look are simple ones |
| `rendom-cli` | `rendom frame --scene FILE --at 20f\|1.5\|box.hit+0.2 [--time FILE] [--quality NAME] [--out FILE]` | all other commands |

## 10. Who writes which file

`rendom-core/tests/borders.rs` checks that no file has two owners.

```text files
first-frame: crates/rendom-render/** crates/rendom-cli/Cargo.toml crates/rendom-cli/src/still.rs crates/rendom-cli/tests/still.rs
motion: crates/rendom-motion/** tests/fixtures/motion/**
geometry: crates/rendom-geometry/** crates/rendom-mesh/**
look: crates/rendom-look/**
film: crates/rendom-scene/** tests/fixtures/tower/**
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

| Worker | Test command | Start from |
|---|---|---|
| first frame | `cargo test -p rendom-render -p rendom-cli` | fixture, `Runner`, `arrival.slang` |
| motion | `cargo test -p rendom-motion --features gpu` | `operator.rs`, `evaluate.rs` |
| geometry | `cargo test -p rendom-geometry -p rendom-mesh` | `piece.slang`, `hit.slang`, `pieces_at` as mover |
| look | `cargo test -p rendom-look` | `Hit`, `Surface`, `looks`, fixture |
| film | `cargo test -p rendom-scene` | `scene.rs`, `state.rs`, the tables in `tests/fixtures/tower/` |
| operations | `cargo test -p rendom-cli --test commands` | `Envelope`, `FrameInputs`, `rendom-jobs` |
| layout | `cargo test -p rendom-layout` | `Scene`, `FrameState`, `Camera::screen` |
| clock and revisions | `cargo test -p rendom-store -p rendom-clock` | `FilmTime`, `When`, `Error` |
| sheets | `cargo test -p rendom-sheet` | `Image`, layer `ids` |
| guide | `cargo test -p rendom-cli --test guide` | `rendom frame`, `Envelope`; its first commit, the table of commands, also changes `commands/mod.rs` |
| kit | `cargo test -p rendom-kit` | `film.slang`, the field in `tests/fixtures/tower/shaders/`, own film with a distance file |
| form | `cargo test --release -p rendom-form` | the shapes of `rendom-kit`, which need no card |
| parts | `cargo test -p rendom-parts` | `docs/AGENT_WORKFLOW.md` section 3, `rendom-layout`, the tables of the tower; its one key for the ring lies in `rendom-layout` |
| letters | `cargo test -p rendom-letters` | `film.slang`, `Table` |

- The **fixture** `tests/fixtures/first/` is shared and read only: `scene.json`, `time.json`, `field.slang`, `grey_stone.slang`. A plane, a ball as field, a resting and a flying box, a wall of four pieces, a cut.
- `Scene`, `state_at` and the operator types are contracts, too. Their owner may add to them, but tells Lovelace before changing what is there.
- Only the CLI prints.
- Library crates offer functions; commands for them are written in `commands/`, one file per noun.
- `rendom-cli/Cargo.toml` already names every crate that exists. Another library for `commands/`: ask Lovelace.

### Corrections the tasks need

**First frame (AE-22).** The command is `rendom frame`. It needs a time file: `--time FILE`, or `time.json` beside the scene. Frame 0 shows the box still waiting; use frame 20 (in flight) and 24 (landed). Compare memory through the `fields` in `rendom_shader::Layout`. Parts of a frame are core, motion, scene, shader, gpu, graph, render, image, output, check, cli; not cache and jobs. The simple passes of section 7 live in `rendom-render/slang/`: rays, hits and looks in separate shaders from the start. Leave `src/points.rs` as an empty slot. Create `names`.

**Motion (AE-12).** Test command with `--features gpu`. The draft's arc and turn are now `lift` and `spin`. `Motion::landed(open, close)` is right for every motion, also for a fall after the landing; `landed_rows` means "for the rest of the film". Arrival times are relative to a strike. The own film folder of the fixture is `tests/fixtures/motion/`. Copy to points writes a table before the film.

**Geometry (AE-5).** Add: the second structure for landed pieces; the plane as a third kind of thing; bevels stay inside the box. "Time samples" are the samples of section 8. The mover of the fixtures is `pieces_at`. Rays and hits are buffers between passes; a second pass answers shadow rays.

**Look (AE-6).** One crate, `rendom-look`, instead of light and post. It never traces: it writes rays and reads hits. Each look of a film is a pass. Stills come from an example of the crate, because the CLI is written at the same time. It reads `looks` of the scene and owns the list of random dimensions from 4 on. Denoising is one switch in `Quality`.

**Film (AE-7).** Revisions are gone from here; they are in `rendom-store`. `rendom scene validate` does not exist: use `Scene::read` in a test. From the layout tables: sort stones by arrival; write `arrive` as ticks before `tower.hit` (frame 96); one object for each of the three materials, together in the group `tower`; spin and lift as columns; panes as pieces with a track `window_light`; the core as a distance field that rises. The tables themselves belong to the layout designer. Strikes for the checks are a plain list of ticks.

**Operations (AE-8).** Files `src/commands/` and tests only; `main.rs` calls them already. Finish a frame's ticket after its file is written.

**Layout (AE-24).** `Group` with `scale`, and the plain `Object`, exist in `rendom-scene`; own only relations and wishes. The result must have a `looks` entry for each `look`; the example in section 3 has none, so give defaults. `clock` in the example's text is not a key of the plain scene. A thing of many pieces has its built-up box at any time, so `place.floating` needs no knowledge of flights.

**Clock and revisions (AE-23).** On main and fitting; no correction.

**Sheets (AE-25).** On main. Names for the id layer come from the scene: name and `ObjectId`; object is the first channel, piece the second.

**Later tasks.** *Agent commands (AE-26)*: relations become places in the CLI, by a call to `rendom-layout` before `rendom-scene`; no change in the scene crate. *Dust (AE-13)*: `rendom-dust` and `rendom-render/src/points.rs`. *Operators (AE-14)*: scatter and fracture run before the film. *Simulation (AE-15)*: also writes the cache's writer. *Shading (AE-20)*: its input is `pattern_point + pattern_offset`.

## 11. Worked example: the tower's flying stones

The scene, shortened. The stones of one material are one object:

```json
{"name": "tower_wall", "class": "tower", "size": [11.4, 11.4, 35.2], "at": [14, 4, 17.6], "look": "slate_wall",
 "build": {"kind": "pieces",
  "table": {"id": {"u32": [0, 1]}, "seed": {"u32": [2086981357, 1118887812]},
   "rest_place": {"vec3": [[5.04, 0.77, -17.26], [4.89, 1.51, -17.27]]}, "full_size": {"vec3": [[0.43, 0.62, 0.65], [0.44, 0.81, 0.65]]},
   "start_place": {"vec3": [[56.7, -5.0, -36.0], [66.4, 37.0, -41.6]]}, "spin": {"vec3": [[2.4, -3.4, 0.1], [0.5, -2.8, 0.2]]},
   "lift": {"f32": [5.2, 7.0]}, "arrive": {"i32": [-137934, -137286]}},
  "operators": [{"name": "fly", "operator": "arrival", "set": {"land": "tower.hit", "flight": 0.62, "power": 2.2}}]}}
```

In a real film scene, `"table"` points to an external file `{"file": "tables/tower_wall.<digest8>.json", "digest": "<sha256>"}` so the scene text stays short. Places in the table count from `at` (`[14, 4, 17.6]`), unturned, and `Object::pieces()` places them in the world.

What happens for sample 3 of frame 40:

1. `state_at` gives the camera; `sample_tick` the moment, tick 80,750 at half open shutter. No earlier frame is needed.
2. `arrival` runs on the card for each row that has not landed: `PieceRest` and start in, `PieceNow` out. Stone 0 landed at 192,000 - 137,934 = 54,066.
3. `Motion::landed` says how many rows lie in the second structure. The others become instances and are built.
4. `trace` answers with a `Hit`. A flying stone's pattern point is the same as in the wall.
5. `surface.slate_wall` asks the material at pattern point plus offset, `light` lights it, the sample is added.

A new voice take moves `tower.hit`, and all stones land later without a change in the scene.

Which of the owner's five needs (the brief) is served by what:

1. **Scripted motion of up to 1 million pieces:** `Operator`, `arrival`, `Motion::landed`, pure functions of the tick.
2. **Millions of points:** `PointRest`, `PointNow`, splats, sums in whole numbers.
3. **Attributes and fields:** `Table` with columns of the film, `Graph`, `film_distance`.
4. **Simulation with history:** `rendom-cache`, any frame read alone.
5. **Pieces and fields in one world:** one `Hit`, one `trace` pass and one `shadow` pass for both.

## 12. Dependencies and licences

All allow commercial use. What these libraries bring along is under MIT, Apache-2.0, BSD, ISC, Zlib, 0BSD, Unlicense or Unicode-3.0 (`cargo tree --workspace --format "{p} {l}"`).

- MIT or Apache-2.0: serde, serde_json, sha2, ash, cc, half, thiserror, png, crossbeam-channel, tempfile, gltf
- Zlib, Apache-2.0 or MIT: bytemuck, fontdue, zune-jpeg
- BSD-3-Clause: exr
- The licence of the DejaVu fonts, beside them in `rendom-sheet/assets/fonts`
- Apache-2.0: rapier3d and parry3d (the physics of `rendom bake`, linked as libraries; whoever only draws does not call them)
- MIT: bincode
- Apache-2.0 with LLVM exception: Slang 2026.24.2, a tool outside the repository

Foreign code: the mixing step of the random numbers follows the finalizer of MurmurHash3 (aappleby/smhasher, public domain), noted in both files.

### What a public repository may hold

- Documents, guide, code, tests and examples carry no names of films, studios or artists, no private files and no lists of what runs on somebody's computer.
- Films and projects live outside; tests read only `tests/fixtures`.
- Whatever is taken from others stands above with its source and licence.
