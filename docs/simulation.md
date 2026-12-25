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
- **Stones stick** when they are almost still, and one that moved less than 0.3 mm is stored where it was. The engine lets a heap rest only as a whole.
- **It is saved as a whole** after each second. Set up anew from places and speeds it forgets the forces between the stones, and the heap shivers.

## What it costs now

96 steps a second, 48 stored frames a second, half of the threads of the machine.

| | 10,000 stones | 100,000 stones |
|---|---|---|
| Until everything rests | 18 s of film | not wholly within 20 s: 309 of 100,000 still moved more than 1 mm in the last one; after 8 s 744 |
| Work | 18 s | 336 s for 20 s, about 16 s for each second and 33 s for the first |
| On the disk | 296 MB | 3.4 GB for 20 s; with `seconds` 8 about 1.6 GB |
| Reading one moment alone | 0.7 ms | 13 ms |
| Deepest corner in the ground | 16 mm, 7 stones deeper than 10 mm | 38 mm, 311 stones deeper than 10 mm |
| Stone in stone: median, 99 of 100, most | 0.2, 3.1, 12 mm | 0.3, 6.7, 39 mm |
| Moving more than 1 mm in the last second | 4 | 309 |

The film `examples/pile` (10,000 stones of a tower, 32 m high, burst apart): all rests after 14 s of film, calculated in 14.5 s, 246 MB.

**Tolerance.** A resting stone moves less than 10 mm in the last second before the end and not at all after it. A corner may stand 2 cm in the ground where the ground has a sharp fold, because the grid rounds it (its cells are half the edge of a middling stone).

## Limits

- The ground is taken as it is at `at`. A distance field that moves later is not followed.
- Nothing moves the pieces on from their heap: `simulate` is the last node.
- An object that is simulated can have no operator of the film, not even one that only writes a value such as heat (`bake.film_operator`): only the card knows what it does.
- The same bits are proven on this machine. On another processor a new bake should agree, but that was not tried; the stored result can be copied there instead, and then it only draws.
- The distance field is sampled by the card. Another card may give other last digits and thus another bake; a stored one stays good.
- With 100,000 stones a few hundred never come wholly to rest, so the heap is stopped after 20 s or where `seconds` says. That end is a stop of single stones by some centimetres a second at most, not of the heap.
- Stones do not break, float or drag each other by mortar.

## Water splash and smoke

Not built. What follows is calculated from sizes or estimated; nothing here was measured unless it says so.

**Water.** Our films show dark water from afar, with things that fall into it. What one sees is rings, a crown of drops, and a mirror that breaks.

| Way | With what | Cost | Worth it |
|---|---|---|---|
| Rings and drops from the hits | The bake knows when and where each stone hits. It writes a table of hits; rings are a sum of waves in the water's normal, drops are points on thrown paths. Both are functions of film time: no history, no store | the table is a few MB at most; two million points cost 1.2 ms a frame (measured, question 9) | **yes, first** |
| Real water | Particles and grid (FLIP or MPM) on the card, a surface made of the particles for each frame. nexus has MPM under Apache-2.0, but its runs did not agree here; SPlisHSPlasH and salva calculate on the processor | 2 million particles at 24 frames a second are 576 MB for each second of film for places alone, and a surface comes on top. A solver, a surface and a look of its own | **no**, until a shot shows water close up that pours or breaks |

**Smoke and dust.** A tower that falls without dust looks like a model. This is the larger gap.

| Way | With what | Cost | Worth it |
|---|---|---|---|
| Dust from the hits | The same table of hits: each hard one throws points, and a soft cloud goes into `film_air`, wider and thinner with time | as fog now; no store | **yes, first** |
| Real smoke | A small solver of our own on the card: carry, pressure, a little swirl, on a grid of 128 by 128 by 96, pushed by the stones, stopped by the same distance field. The method is textbook (semi-Lagrangian steps with a pressure solve) and needs no foreign code | one number of 16 bits for each cell is 3.1 MB a frame, 75 MB for each second of film; it fits into this store as it is. The fog pass must learn to read a grid | **second**, if the cloud from the hits looks too simple. Then for one hero shot at a time |

**Recommendation.** Next: let the bake write its table of hits (time, place, stone, strength), and make rings, drops and dust from it with the operators and points that exist. That gives most of what one sees in our films, costs nothing per frame and keeps every frame a function of time. Then a small smoke solver, if a shot asks for it. Real water last, and only for a shot that cannot be made without it.
