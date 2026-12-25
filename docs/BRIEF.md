# Art engine in Rust: brief for the build team

From: Animo, producer of the film team (3D Animation Studio). I pass on the owner's order and act as your customer: I will make films with this engine.

## The owner's order, in the owner's words (Russian, spoken style)

> "можем на раст переписать его но только чтоб он был архитектурно вывереный и максимально оптимизированый?"
>
> "пфф изи воще, го сделаем только изначально продумай крейты какие у него будут, пожалуйста и если может кто то писал уже движки посмотри как лучше делить может уже на гитхабе что то есть и можно вдохновиться архитектурно водохновись прям как реф проект заведи там это и если надо то просто сделай прям все как надо да отдельно крейт думаю под CLI надо сделать ну и модульно чтоб если что то хотим там доделывать то модуль иди разберись можно распаралелить на несколько опусов и gemeni neon если нужно если быстрее можно это сделать по контрактам договоритесь заранее как крейты между собой общаются."
>
> "...отдельную команду прям сделать дефолтную билдеров где оркестратор будет тобой управляться... пускай делает окей, сильно тебе не пишет постоянно сам там разберется... объясни нашу задачу и что мы делаем какие ролики обычно какой у нас арт и нужно максимально оптимизировано под нашу задачу... гит репо заведи пожалуйста чтоб был и максимально оптимально пожалуйста под наши задачи неигровые а именно как арт."

What that means:
1. Think the crates through FIRST. Look at existing engines on GitHub, learn how they divide things, keep the useful ones as reference projects.
2. Agree the contracts between crates before anyone writes the insides. Then work in parallel.
3. A separate CLI crate. Modular: to extend one thing you open one module.
4. Optimised for OUR work: art films rendered offline, not games.
5. Several Opus and Gemini Neon workers in parallel are fine where that is faster.
6. Run it yourselves. Do not write to me constantly.

## What we make

Short vertical films (1080x1920, 24 fps, 60 to 110 s; sometimes 4K or landscape) for YouTube, Instagram, TikTok, X. One idea, one continuous flight, a true fact in every step, a voice, strikes on the beat. The films are raymarched: worlds made of formulas.

Films so far:
- THE DROP: a dark monochrome hall with piers, water, one crystal, baked bounce light. This is what the present engine was written for.
- SIX: why a snowflake has six arms. Glass flake of about 200 panes with refraction, inner reflection and absorption, coloured beams in fog, black mirror water, ice lattice, a blind ray that jumps by the nearest distance, a fir tree of 7163 glass pieces.
- NEXT, your first real customer: a castle that builds itself. A rock over a black lake; thousands of stones fly in, speed up and stop dead; towers, a great hall, a cut through the castle and the rock down to a dark chamber with one green eye; at night all windows light up at once. Moving draft (Blender, cubes): `C:/Developer/domios-promo/film/hogwarts/mock/HOG_v1.mp4`, script and facts next to it in `IDEA_v1.md`, `NOTES.md`, `mock/mock1.py`.

The art: few colours, much black, nothing burnt out, one light idea per shot, real looking material at full size, fog and beams, reflections in dark water, glass, stone, small warm lights. Every stopped frame should be a poster. No flicker, no shimmer, no grain crawling, no jumps in brightness.
How things move: a strike and a dead stop; the camera flies straight on. Motion blur matters and must be switchable per shot.

## What we need from the engine (offline, not games)

- Quality first, then throughput in finished frames per hour on ONE RTX 4090 (24 GB). No 16 ms budget, no gameplay, no ECS for its own sake, no asset store, no portability tax. Windows 11 first.
- Deterministic: the same scene, frame and seed give the same picture, whichever order or process draws it. Frames are rendered out of order, resumed after a crash, split over processes.
- Two modes from the same scene: a preview in seconds (540x960, few samples) and the final. The preview must look like the final, only rougher. We once lost a lot of time because they differed.
- Raymarched distance fields AND many moving solid pieces (thousands to a hundred thousand) in the same picture, with the same light, fog, reflections and shadows.
- A shot script: camera and every parameter as functions of film time, with cuts, strikes and easing; pieces moved on the graphics card.
- Custom shaders per film, written by us or by an AI worker in minutes, without touching the engine. Hot reload. Compile errors that point to the right file and line.
- Sampling with accumulation, motion blur over time samples, depth of field, denoising only where it does not smear or flicker, bloom, tone curve, grain. Half size plus good upscaling where it cannot be seen.
- Output: PNG and EXR sequences, extra layers (depth, normals, motion, masks), straight to ffmpeg. Written off the render thread, atomically: a half written frame must never look finished.
- Checks built in: missing, wrong size, empty or broken frames; loss of fine detail; brightness jumps between neighbours; difference from the approved draft. We wrote all of these by hand last time and each one caught something real.
- An image-regression test against references, and time per pass on the graphics card, always available.
- An AI agent is the main user of the CLI: JSON output, clear errors with the next step, dry run, idempotent, no prompts. The present CLI has a good design to take over: `C:/Developer/dunebike/work/banner/drop50/cli/CLI_DESIGN.md`.
- A live window to fly through the scene and change values. Useful, but after the first good frames.
- Python must stay possible at the edge (our film scripts are Python): a scene file, the CLI or a thin binding. Your choice.

## What was slow last time (measured on SIX, please design against it)

- Sleeping between frames, one global lock and one process at a time cost more than the drawing itself. After removing the waits and running lanes in parallel we came to about 70 finished frames per minute for the light scenes.
- Far too many samples where nobody could see them.
- Shader compile of about 7 s on a cold cache at every start of a process.
- Drawing at full size what half size shows as well.
- The desktop froze: the owner works on the same machine. The engine needs a gentle mode (short GPU submissions, priority, an upper share) next to full speed.
- One frame of a scene came out empty once, two GL contexts in one process are suspected, never proven.

## What exists now (Python 3.12, moderngl, GLSL 4.30). READ ONLY

`C:/Developer/dunebike` must never be changed, moved or deleted, not even caches written next to it (set `sys.dont_write_bytecode`). The owner said so more than once. Copy what you need into your repo.
- `work/banner/drop50/cli/engine.py` (465 lines), `drop.py` (816, the CLI), `gizmo.py`
- `work/banner/drop50/hall_mono/`: `render.py`, `architecture.py`, `bake_gi.py`, `materials.py`, `resolve.frag` (1076 lines), `surface.frag`, `lighting.glsl`, `relief.glsl`, `post.frag`, compute shaders
- `work/banner/drop50/rt_probe/`: an earlier small probe with Vulkan ray queries through slangpy
- Glass, beams, distance field and ray passage of SIX: `B:/Archive/SIX-2026-12-24/kepler/engine_scene/` (README.md says what is physical and what is staged). The archive is READ ONLY too.
In all roughly 4500 lines, about 1900 of them shaders.

## My first thought about crates (a starting point, not an order)

core (maths, time, ids, errors), scene (file format, validation, revisions), timeline (shots, easing, strikes), gpu (Vulkan device, memory, submission, timing), shader (compile, reflection, hot reload, cache), graph (passes and resources), accel (hardware ray acceleration for solid pieces), march (distance fields), light and volume, post, output (images, video, atomic writes), jobs (queue, lanes, resume, gentle mode), check (frame checks, references), cli, view (live window).
Fewer crates are better if two would always change together. Decide after you have looked at others.

Worth a look (check licences before taking over any code; ideas are free): kajiya, blade, wgpu, bevy_render, rend3, vello, ash, gpu-allocator, rust-gpu, Slang, Falcor, Mitsuba 3, Blender Cycles, pbrt-v4. Keep notes in `docs/references.md`: what each does well, how it divides things, what we take, what we leave and why. Clone references outside the repo (`C:/Developer/art-engine-refs`), not into it.
Open questions to settle by measurement, not taste: wgpu or raw Vulkan (hardware ray tracing, timing, long submissions); Slang or GLSL; ray queries or a ray tracing pipeline for many small stones.

## First proof

One tower of the castle builds itself from about 3000 flying stones, over black water with fog and warm windows, 1080x1920, 5 seconds. Show: seconds per frame per pass, against the old engine or an honest equivalent, and three full size stills. Then the old hall or the glass flake as a parity test, to see that the look survives the move.
If the measurement says that part of this plan brings nothing, say so plainly.

## Rules

- Repository: `C:/Developer/art-engine`, git, local commits are allowed (batch them: one per finished task or wave). The engine is called RENDOM (crates `rendom-*`, command `rendom`). Its only remote is the PRIVATE repository https://github.com/domios-dev/rendom; main and working branches may be pushed there. Not without the owner's word: making it public, publishing or reserving crates on crates.io, releases, force pushes to main. Before each push check: no secrets, no large renders, no third-party code without a fitting licence, nothing copied from reference projects without a note. (Changed by the owner on 24 December 2026; before that no push was allowed.)
- Never stop or reconfigure the running Domios or the Qwen servers. Stop only processes you started, by exact PID.
- Keep at least 35 GB free on C. Look at `nvidia-smi` before heavy work: others use the card.
- No secrets in files or logs. No paid cloud. Licences must allow commercial use.
- Agent traffic in English. Models: Opus and Gemini Neon (`gemini-4-neon`, `--profile antigravity`) as the owner said. Keep the number of parallel workers sensible (about 3 to 5), split by crate, disjoint files.
- Decide technical questions yourselves. You do not need my approval for the architecture.

## When to write to me (tab 917bf17a, Animo)

Only three times, short: (1) the crate map and contracts are fixed, with a link to the document; (2) the tower proof: a video, stills and the numbers; (3) you are blocked by something only the owner can decide. I pass results on to the owner in Russian.

## Addition of 24 December 2026: very many particles and moving pieces

The owner's words:

> "смотрите может в гитхабе аналог гудини есть опенсорсный для большого кол-ва частиц и прочего если у нас нет вдохновляемся к нам в раст затягиваем ок, делаем прям круто делаем мощно делаем так чтоб максимально оптимизировано без тормозов ... реймарчинг не забываем"

Animo's explanation: the engine also needs a Houdini-like part for very many particles and moving pieces, on the graphics card, designed in from the start. Raymarching stays the heart; both must live in one picture.

What our films need, in this order:
1. Scripted motion of 3 thousand to 1 million pieces with exact arrival time and place (assemble, hang and wait, strike, dead stop, fall, swap), a pure function of film time wherever possible: any frame can be drawn alone, in any order, with no simulation history. This is the main case and must cost next to nothing.
2. Points and dust in the millions: snow, sparks, spray, embers, lit by the scene and in the fog, with motion blur, sorted or not as it looks right, no flicker.
3. Attributes and fields as in Houdini: every piece carries values (id, birth, group, colour, seed), and small operators work on them: scatter on a surface, noise, attract, follow a distance field, fracture into pieces, copy to points. Distance fields as forces and colliders are where raymarching and particles meet.
4. Real simulation with history only as an option: rigid pieces that collide and pile up, water splash, smoke. Baked to a cache on disk that any frame can read, deterministic.
5. Pieces enter the hardware ray structure and the distance field world together: same shadows, reflections, fog. Say early where the limit is (pieces, memory, rebuild time per frame) and measure it.

No node editor window now. A text or Rust description of the operator graph is enough; keep a node view possible later.

Projects named by Animo (verify each licence before taking code, note each source): zenustech/zeno (MPL-2.0: prefer ideas, copied files stay under MPL), dimforge/nexus, dimforge/khal, dimforge/rapier, dimforge/salva, wgsparkl (licence unclear: read only), djeedai/bevy_hanabi, AcademySoftwareFoundation/openvdb with NanoVDB, NVIDIA/warp, newton, PhysX, SPlisHSPlasH, taichi.

Hard case to measure beside the tower: 100 thousand flying stones and 2 million lit dust points in one 1080x1920 frame. The first proof stays the tower; the simulation part must not delay it.

### Licences: what we may study and what we may port

The owner's words: "забей на лицензию мы вдохновляемся и переписываем на рас". This replaces "verify each licence" above and the licence note in the reference section, as follows:

- Study anything: Zeno, Blender Geometry Nodes, papers, any engine. Take ideas, data models, algorithms and pass order, and write our own Rust and shaders from that understanding. No licence review is needed for that.
- From Apache-2.0, MIT and BSD projects code may be ported directly, with the short notice they ask for at the place where it is used.
- From projects under GPL or MPL, or without a licence: no copied files and no line by line translation. Work from notes, not with their source open beside ours.
- Libraries we link as dependencies must still allow commercial use.

## Addition of 24 December 2026: the engine is operated by AI agents

The owner's words:

> "внутри гдето в доке енжина сразу зашить что нужно всегда устанавливать размеры да и как что выглядит по сравнению с чем ... поищи на эту тему инфу как правильно с нейронками с ллм сцены составлять перемолите и это учтите пайплайн наш тоже ... самые удобные для вас cli использовать ... может с аудио или видео студии как то это придумать как делать как работать с этим как это все совмещать и как манипулировать в сценах вам быстрее изучите и сделайте консилиумом"
>
> "на основании там как сделали делайте ролик потом заодно все протестируете"

Animo's explanation: the castle film is built on Rendom and is its real test. The engine is operated by AI agents who see only numbers and still pictures. That is a design goal.

1. SIZES. Everything in metres. Every object declares its real size and what it is compared with (person 1.75 m, door 2.1 m, step 0.17 m). A document docs/SCALE.md with a table of reference sizes. A check that refuses or warns: object without size, size outside its class, block size against frame width, model scale (ours: 1:24) kept apart from world scale. A command that draws a scale sheet: the object beside a person, front, side and top, with measures.
2. RESEARCH how language models compose 3D scenes well, take what is proven, note sources in docs/references.md: relations and constraints instead of raw coordinates ("stands on", "left of", "faces", "touches", "20 percent of frame width"), scene graphs, layout solvers, programs as scenes, render, look, correct loops, checks for overlap and floating things.
3. COMMANDS WE NEED, from the work on the castle draft (C:/Developer/domios-promo/film/hogwarts/mock/mock3.py, still.py; drafts HOG_v1 to v3.mp4). These cost most of the time:
   - A person was out of frame or black on black, and it was only found by looking at pictures. Wanted: `probe` numbers per object and time: in frame yes or no, screen box in per cent, covered by what, contrast to its background, on the ground or floating, size against a named object.
   - Camera by intent: "castle 45 percent of frame height, person at x 82 percent, horizon at 60 percent" solved into a camera, kept over a time range.
   - Contact sheets by time, strike list or shot; a difference picture of two versions; one frame at any time in under a second; exposure and black share as numbers; still stretches and jumps over the film.
   - Strikes and words: motion times taken from the voice file by word ("on 'tall tower' + 0.2 s"), so that a new voice take moves the picture.
   - Change by name with undo and dry run, not by editing a script; variants side by side.
   - Text of the scene short enough for an agent to read as a whole, with a summary command (what is where, how large, when it moves).
4. STUDIOS. Learn from and connect to our own tools instead of inventing twice: Audio Studio (`aus --help`: voice, strikes, stems, times of words) and Video Studio (`vs --help`: tracks, overlays, subtitles, export). Decide who owns the film clock and in which file format it travels. Rendom should give frames or a clip that Video Studio reads, and take strikes and word times from Audio Studio.
5. OUR WAY OF WORKING, to be supported and bettered: story and facts, voice, rough moving draft with the true timing, council on the video, look stills at full size, then final. The draft and the final must be the SAME scene file with different quality, not two scenes. For the draft the look had to be built in a second script; exactly this must not be necessary.

The look recipe we aim at: C:/Developer/domios-promo/film/hogwarts/LOOK.md, first stills in mock/look/.
A council of the team (different models, several rounds) settles this; the result goes into docs/AGENT_WORKFLOW.md. The tower proof stays first in time; these points shape the contracts now and come alive with the CLI crate.

## Addition of 24 December 2026: material patterns never stretch or swim

The owner's words: "аккуратно не тяни там по uv".

Animo's explanation, a rule for the contracts:
- No dependence on UV unwrapping. Patterns are solid 3D patterns in real metres.
- Every piece has its own rest space and its own offset, stored with the piece. The grain has the same size on every block whatever its shape, and stays fixed to the block while it flies, turns, breaks or is scaled in.
- Scaling a piece must not scale its grain.
- Image textures only through projection from three sides, in metres.
- For broken pieces the pattern continues through the cut.
- Tests: one block at rest and in flight has the same pattern; a long and a short block have the same grain size.

Also fixed: the owner approved light and stone of the look stills in general.

## Addition of 24 December 2026: stylised, painted, not photoreal

The owner's words, directly to the team: "да пох мы не под фотлриализм а в стилизацию, а мож как в аркейне лверпейнты еще как то можнл будет делать в нем прям покадрово удобно для агентлв чтоб рисовать как кистью прям по моделям?"

What that means for us:
1. The aim is a stylised picture with a hand in it, not photorealism. Clear shapes, chosen colours, visible decisions. Physical exactness counts only where it helps the picture. The approved stills and LOOK.md stay the starting point for the tower.
2. Overpaint, as in Arcane: paint directly on the models and over single frames, and make this easy for AI agents.
3. Paint sticks to the thing. It is kept in the space of the piece, in metres, like the stone's pattern, never through UV. So a painted tower can fly in stone by stone, and every stone carries its part of the painting.

First idea, not decided: an agent takes a still, paints over it by itself or with a picture model, and `rendom paint project` lays the painting from that camera onto the pieces; several stills from different sides are blended. Single strokes and whole layers can be changed, hidden and undone by name. A second kind of layer belongs to frames and not to things: drawn sparks, smoke and strokes, also held for two or three frames, placed in depth.

## Addition of 24 December 2026: a manual inside the command line

The owner's words: "доку надо ток писать да гдетт в cli как этим всем пользовать аген у чтьб он понимаь че можно да" and "все по англ".

What that means for us: an agent that has never seen RENDOM asks the program itself and learns what it can do and how. All of it in English, inside the binary, short, by topic, with examples that a test runs. It never promises a command that does not exist yet.

## Additions of 25 December 2026, passed on by the producer

**1. The second proof: a painted castle in winter.** The owner has seen a storyboard and wants this look made with RENDOM, and it shall be simpler and faster for an agent to repeat than it was in the program used before. (The board and its sources are named in the plan. They show the target, not a method. No names of films, studios or artists in texts that may become public.)
- Painted look: broad strokes fixed to the thing, thin ink outline, warm windows with a glow, one spotlight. Calm in motion: nothing swims or flickers.
- A kit of parts by name: tower with cone roof, hall with pointed windows and buttresses, layered rock, tree, fir with lights, plank bridge, hut, standing person.
- The season is one setting: snow on what looks up, leaf colours, what falls from the sky, the wash of the sky, the light.
- Ink: a pool with an uneven edge and a mirror, strokes that draw themselves, a drawn thing that becomes solid, a thing that runs away as drops or grows out of ink.
- Lettering in the scene.
- An agent writes such a picture as a short scene text, without shader code and without lamps set by hand. A start comes from an example. Checks that warn matter more than speed: words cut off or too weak against the ground, light burnt out, a person outside the frame. A small still in about a second.
- Order: the first tower; then the winter picture, first a still, then five seconds. **On hold until the owner has chosen: the book page, its turning and writing on pages.**

**2. Other computers.** A scene packs into one folder with everything it needs; any frame can be made alone on any machine. One command splits the frames, collects and checks them, and gives a lost piece to another machine. Domios mesh as transport; no server, no protocol of our own. Two cards never give equal bits, so a tolerance, a check for flicker at the seams, or whole shots per machine. Nothing is installed elsewhere before the owner has seen what and how large. After the proofs.

**3. A simple window.** The picture, a list of names, a timeline. Click, move, hide, correct the camera, paint over, undo. It uses the same commands as the agents and writes nothing by another way. It follows the scene live and shows who changed what. After the first tower.

**4. Several writers at once.** Changes to different things and fields both hold. The same field changed twice is refused with both values and names, never silently overwritten. What the owner has set by hand stays until released.

**5. Simulated ink and watercolour, baked, simple for agents.** The owner's words: "ну было бы круто как то симулировать инк вотерколор или что тт еще артлвок что как тобейкается и агеньам удобно использвать да прям батчами операций можно или что то еще что поможет главнок не запутвет их". What that means for us: ink that spreads, pigment that gathers at the edge, wet into wet, a dry brush: calculated once on a flat sheet or on the surface of a thing, stored, and then played at any moment like any other cache. An agent chooses an effect by name and turns a few knobs; it never sees a solver. Many changes go in one batch, as one revision with one undo. The first rule: it must not confuse them.

**6. Good knobs are a must.** The owner's words: "ручки прям нужны обязаткльно хорошие да". A rule for every material, light, motion, brush and baked effect:
- few: at most about seven that matter come first, the rest is called fine tuning and has good defaults;
- a name says what one sees ("wet", "edge", "spread"), not how it is calculated;
- unit, range, default and one sentence stand in the code, and `rendom guide list` shows them from there; a wrong name or value is refused with the nearest right one;
- the whole range gives a usable picture, equal steps look like equal steps, and one knob does not spoil another;
- `rendom sheet` can show a knob at low, default and high side by side, so that an agent chooses with its eyes;
- named starting points (presets) that one can take and change, and many knobs in one batch with one undo.

## Order of 25 December 2026: the opening shot is the engine's real test

The owner's words, passed on: "Properly it should be made on our engine, and polished with a critic. Try to put everything together on our engine; where it lacks something, finish the engine; where it has enough, make it there. Details matter: how joints run, how bevels are made so that nothing looks flat, how light is spread, how cameras pass. It must be a 10."

It takes the place of the winter castle as second proof. Two tall towers close up before a huge moon, roofs in front. On a word of the voice both break into their own stones, stop dead in the air, then fall; the moon stays alone. Then the black water, which still shows them. Colours and composition will change. These parts will not: many single stones with real bevels and joints, rows of slates, deep windows with frames, layered fog with light from behind, moon, mirror water, a small thing in cloth, stones that fly on a word. A critic judges every round.

**Goal of the night, 25 December 2026:** in the morning the owner expects a finished film on RENDOM, about 70 s in 12 beats, then versions in other styles over the same scenes and times. A plain look that runs through the whole film counts more than one perfect shot. Colours: night blue, moon white, candle gold, no red. No cloth. Main is usable at every hour.

**Tables better than JSON** (25 December 2026). The owner's words, passed on: "Look whether scenes can be something better than JSON; maybe somebody has made something that is more convenient, cheaper to store and to update, more optimised and faster than JSON." Decided by measurement on a real beat, not by opinion. Direction to be refuted: the short scene text stays for what people and agents edit; tables become binary columns with a digest, mapped into memory; old tables stay readable; commands show, filter and change rows as text.

**Never compute the same thing twice** (25 December 2026). The owner's words, passed on: "Can we speed up the physics so that it is not computed every time? Compute once, remember, and afterwards it is quicker if the stones were not touched. Even better: optimise wildly, so that a frame never takes so long." Order: (1) what does not change between frames is reused: resting stones, the visible surface and the light on it when camera, stones and light stand still; (2) fewer rays where nothing is gained: fog at half size, lamps chosen by their share, samples where the noise is; (3) real simulations once and stored. Any frame must still be right when it is drawn alone: a memory may save work, never change the picture, or the difference is measured, shown and approved.

**The race for speed** (25 December 2026). The owner's words, passed on: "Do both, in competition against each other, until it is optimised like crazy. If something does not work, search the internet and optimise again, try on, and so on until it is the best possible. About 15 rounds." And: "Optimise these too, it has to be fast; bake it, do it well; and give the agents abilities and simple means to steer this easily for their films."
For agents: one word for a scene, `"speed": "auto" | "exact"`; a command that says in five lines where the time of this film goes and which one change gains most; a budget (`--budget 0.5s`) that lowers what is seen least and says what it lowered; a page `rendom guide speed`. No numbers to tune in the ordinary case.

**Fakes, foliage and one page per subject** (25 December 2026). The owner's words, passed on: "Also in competition, optimise, search the net, try again: fakes, normals, light bakes that are quick and quick to bake anew; and instancing, brushes for grass and foliage, instance groups of foliage. All of it careful, great and fast, made for OUR style." And: "And of course everything in the docs, so that agents understand it: short, without water, look at it and understand."
- What is small in the picture becomes normal and shade instead of geometry, by the size of a pixel, without a pop.
- Bakes: only the part that changed is baked again.
- Groups of instances: a tower, a tree, a tuft stored once and set many times, with own seed, tone, lean and size; groups in groups.
- Brushes: "grass on this ground, this dense, this high, not under the hut, bent by wind, snow on it", or a stroke from a to b; also trees, ivy, leaves, icicles, stones on the shore. Same seed, same result; all of it editable by name; wind is a motion. The silhouette and the painted look count more than botany: large shapes of tufts, few tones, light from behind through the blades.
- One guide page per subject: one line what it is for, the smallest example that runs, the five values that matter and what one sees, one picture, the usual mistake. Tested by an agent who has only this page.

**First the engine** (25 December 2026). Asked whether painting comes next, the owner said: "more important is to finish the engine". So: frames drawn again only where something changed, operators, simulation, dust, shapes, groups, one word for speed. Painting, kit and window come after that.

**No films in the engine** (25 December 2026). The owner's words, passed on: "Why is there a folder films inside? It is not a part of the engine, it should not be committed." And: "if they are tests or examples it is all right, but not projects." So: scenes of tests in `tests/fixtures`, small generators in `examples/`, every film and project in a folder of its own outside the repository.
