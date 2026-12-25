# Simulation: pieces that collide and pile up

How `rendom bake` works, why this solver, what it costs, where it ends. For authors: `rendom guide simulate`. The contract with the other crates is in `docs/ARCHITECTURE.md`, "Baked cache".

## The solver, by trial

10,000 stones of 20 to 50 cm fall in a loose block onto a hill with a ring around it, given as a distance field. RTX 4090, 24 threads; other work ran beside it, so times are rough.

| | rapier 0.36.1, field as our own contact | rapier 0.36.1, field as triangles of 10 cm | nexus 0.7.0 on the card, field as triangles of 20 cm |
|---|---|---|---|
| Steps a second, inner rounds | 60, 4 | 60, 4 | 60, 4 |
| Time for a step | 16 ms | 16 ms | 13 ms, the first run 62 ms |
| Two runs | the same bits, also with 4 and 12 threads | not tried | **differ**, although its deterministic mode was on |
| Stones that fell through the ground | 0 | 8 | 3 and 4 |
| Deepest corner in the ground | 18 mm | through it | 60 to 65 mm |
| Way in the last second, median and 99 of 100 | 0.01 and 0.5 mm | 0.03 and 7.5 mm | 0.03 and 8 mm |
| Takes a distance field | yes, through its open contact interface | no | no |

**Decision: rapier on the processor, with our own contact against the distance field.** It is as fast as the card for this number, loses nothing, and gives the same bits, on which the whole idea of a stored result rests. It also leaves the card to the film. A solver of our own was not written: this one already meets every need, and the hard part, boxes against boxes in a stable heap, is the part we would have to repeat.

What we added (`crates/rendom-sim/src/solver.rs`):

- **Contact with the field.** Spots on the skin of a stone ask the grid for distance and way out. At most four of them hold the stone, and those of the step before are preferred. Without that, one stone in ten crept over uneven ground for ever.
- **Stiffer contacts** (90 instead of 30 Hz): the deepest overlap of two stones fell from 67 to 9 mm at the same cost.
- **A heap comes to rest.** The engine lets it rest only as a whole, and it holds a piece by other corners in each step, so the last ones creep for ever. Therefore: what has come less than 2 mm since the last stored frame loses its speed; what has come less than 1 cm in a second sleeps, and wakes when something that touches it moves; once 95 of 100 stones lie still, the others lose speed more and more as long as they touch something.
- **No speed out of nothing.** A stone squeezed into a heavy lump was shot out of a quiet heap with up to 12 m/s. Now nothing gets faster by a push than it was, plus twice what pushed it.
- **It is saved as a whole** after each second. Set up anew from places and speeds it forgets the forces between the stones, and the heap shivers.

## Mortar, by trial

Neighbours that touch hold together until a pull or a shear is beyond the strength of the joint. Two ways were tried on the tower of `examples/pile` (10,000 stones, 41,000 joints) on flat ground:

| | A fixed joint of rapier for each | Lumps: what holds together is one body |
|---|---|---|
| The untouched tower after 1 s | its top has sunk by 245 mm | 1 mm |
| Work for that second | 6.6 s | 1.9 s |
| Blown at the foot | the wall is drawn out like rubber before it tears | it tears at once |
| Work for each second of the fall | 9 s | 2 to 3 s |

**Decision: lumps** (`crates/rendom-sim/src/mortar.rs`). What the joints inside a lump carry is calculated from the hits outside: the lump is taken as a net of stones and slightly soft joints, solved by conjugate gradients. A joint that carries too much breaks, and a lump whose joints no longer reach from one end to the other becomes two. No foreign code; the method is textbook.

- **Strength** differs by seed. Lying joints hold half as much as standing ones, and joints between grains (cells of a few stones, a few metres for hard mortar) hold a seventh: so it breaks into lumps along the joints.
- **A hit** goes through the wall in about ten steps. What a stone cannot pass on alone is felt by its whole grain.
- **Resting weight.** The engine holds 1,800 t by 2 to 56 of the 320 stones of the foot, others in each step. That is good for its motion, but it broke a tower nobody had touched. So only the sum is taken from it, and which stone bears how much follows from the net, with a soft prop under each stone that touches.
- **The parts go on** as before if only the broken joint held them, and stop if they were hit themselves.

## What it costs now

96 steps a second, 48 stored frames a second, half of the threads of the machine.

| | 10,000 stones | 100,000 stones |
|---|---|---|
| Until everything rests | 13 s of film | not wholly within 20 s: 11 stones still moved |
| Work | 11 s | 286 s for 20 s |
| On the disk | 227 MB | 3.2 GB |
| Reading one moment alone | 0.6 ms | 8 ms |
| Deepest corner in the ground | 19 mm, 7 stones deeper than 10 mm | 42 mm, 316 stones deeper than 10 mm |
| Stone in stone: median, 99 of 100, most | 0.2, 3.2, 14 mm | 0.3, 6.8, 38 mm |
| Moving more than 1 mm in the last second | none | 53 |

Loose stones, without `mortar`. A tower in mortar takes two to three times the work while it breaks; with 100,000 stones the blow and the first second took 257 s on a busy machine, and more was not tried.

The film `examples/pile` (a tower of 10,000 stones, 32 m high, `burst` 19 at one foot, `mortar` 0.7): all rests after 13 s of film, calculated in 21 s, 221 MB.

**Tolerance.** A resting stone moves less than 10 mm in the last second before the end and not at all after it. A corner may stand 2 cm in the ground where the ground has a sharp fold, because the grid rounds it (its cells are half the edge of a middling stone).

## Limits

- The ground is taken as it is at `at`. A distance field that moves later is not followed.
- Nothing moves the pieces on from their heap: `simulate` is the last node.
- An operator of the film cannot move what is simulated (`bake.film_operator`), because only the card knows where. One that only writes values such as heat may stand beside it and goes on during the fall, as long as it does not read the place (`bake.value_reads_place`).
- Whether a tower falls depends on the blow like in life: with little `burst` it can stand on the rest of its foot, or lean and jam. Then give more `burst`, or less `mortar`.
- Pressure alone breaks no stone and no joint, only pull and shear do.
- The same bits are proven on this machine. On another processor a new bake should agree, but that was not tried; the stored result can be copied there instead, and then it only draws.
- The distance field is sampled by the card. Another card may give other last digits and thus another bake; a stored one stays good.
- With 100,000 stones a few still creep after 20 s, and the heap is stopped there or where `seconds` says. `rendom bake` says how many (`moving`) and how to give it longer.
- Stones themselves do not break or float.

## Water splash and smoke

Not built. What follows is calculated from sizes or estimated; nothing here was measured unless it says so.

**Water.** Our films show dark water from afar, with things that fall into it. What one sees is rings, a crown of drops, and a mirror that breaks.

| Way | With what | Cost | Worth it |
|---|---|---|---|
| Rings and drops from the hits | The bake writes a table of hits; rings are a sum of waves in the water's normal, drops are points on thrown paths. Both are functions of film time: no history, no store | the table is a few MB at most; two million points cost 1.2 ms a frame (measured, question 9) | **yes, first** |
| Real water | Particles and grid (FLIP or MPM) on the card, a surface made of the particles for each frame. nexus has MPM under Apache-2.0, but its runs did not agree here; SPlisHSPlasH and salva calculate on the processor | 2 million particles at 24 frames a second are 576 MB for each second of film for places alone, and a surface comes on top. A solver, a surface and a look of its own | **no**, until a shot shows water close up that pours or breaks |

**Smoke and dust.** A tower that falls without dust looks like a model. This is the larger gap.

| Way | With what | Cost | Worth it |
|---|---|---|---|
| Dust from the hits | The same table of hits: each hard one throws points, and a soft cloud goes into `film_air`, wider and thinner with time | as fog now; no store | **yes, first** |
| Real smoke | A small solver of our own on the card: carry, pressure, a little swirl, on a grid of 128 by 128 by 96, pushed by the stones, stopped by the same distance field. The method is textbook (semi-Lagrangian steps with a pressure solve) and needs no foreign code | one number of 16 bits for each cell is 3.1 MB a frame, 75 MB for each second of film; it fits into this store as it is. The fog pass must learn to read a grid | **second**, if the cloud from the hits looks too simple. Then for one hero shot at a time |

**Recommendation.** The bake writes its table of hits (`<object>.hits.<digest>.rtab`: `tick` from the beginning of the fall, `place`, `strength` in newton seconds, `speed` in metres a second, `stone`). Next: make rings, drops and dust from it with the operators and points that exist. That gives most of what one sees in our films, costs nothing per frame and keeps every frame a function of time. Then a small smoke solver, if a shot asks for it. Real water last, and only for a shot that cannot be made without it.
