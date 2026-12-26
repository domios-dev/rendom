# Simulation: pieces that collide and pile up

How `rendom bake` works, solver choice, cost and limits. Usage: `rendom guide simulate`. Crate contract: `docs/ARCHITECTURE.md`, "Baked cache".

## Solver trial

10,000 stones (20–50 cm) dropped onto a distance-field hill with a ring (RTX 4090, 24 CPU threads, shared machine; rough times):

| | rapier 0.36.1, field contact | rapier 0.36.1, 10 cm triangles | nexus 0.7.0 (GPU), 20 cm triangles |
|---|---|---|---|
| Steps/s, inner rounds | 60, 4 | 60, 4 | 60, 4 |
| Time / step | 16 ms | 16 ms | 13 ms (first 62 ms) |
| Repeatability | bit-identical (4 & 12 threads) | untested | **differs** even in deterministic mode |
| Fell through ground | 0 | 8 | 3 and 4 |
| Max ground overlap | 18 mm | through | 60–65 mm |
| Last-second motion (med / p99) | 0.01 / 0.5 mm | 0.03 / 7.5 mm | 0.03 / 8 mm |
| Native distance field | yes (custom contact) | no | no |

**Decision: rapier on CPU with custom field contact.** Matches GPU speed at 10,000 stones, zero fall-through, bit-identical across thread counts, leaves GPU free.

Additions (`crates/rendom-sim/src/solver.rs`):
- **Field contact:** skin points query the grid; <= 4 contacts kept, preferring prior step's (fixes 1-in-10 eternal creep).
- **Contact stiffness:** 90 Hz (was 30 Hz) cuts max stone-stone overlap 67 -> 9 mm at equal cost.
- **Settling:** <2 mm since last stored frame damps velocity; <1 cm/s sleeps and wakes on neighbour motion; at >=95 % still, remaining touching stones damp progressively.
- **Impulse clamp:** pushed speed <= `previous + 2 * pusher` (prevents 12 m/s ejection from squeezed lumps).
- **Checkpoints:** full solver state saved each second; restarting from poses + velocities loses contact forces and shivers.

## Mortar trial

`examples/pile` (10,000 stones, 41,000 joints), flat ground:

| | Rapier fixed joint / pair | Lumps (bonded stones = one body) |
|---|---|---|
| Untouched tower sink (1 s) | 245 mm | 1 mm |
| Compute (that second) | 6.6 s | 1.9 s |
| Blow at foot | stretches like rubber | tears cleanly |
| Compute / fall second | 9 s | 2–3 s |

**Decision: lumps** (`crates/rendom-sim/src/mortar.rs`). External hits drive a conjugate-gradient stress solve over each lump's joint net (textbook, no foreign code); overloaded joints break and split disconnected parts.
- Seed-varied strength; lying joints hold 1/2 of standing, grain boundaries 1/7 (breaks into lumps along joints).
- Impact crosses a wall in ~10 steps; excess load transfers to the stone's grain.
- **Resting weight trap:** rapier loads 1,800 t onto 2–56 of 320 foot stones (rotating per step), breaking untouched towers. Fix: take total weight only and distribute via net with soft props.
- Unhit broken parts keep moving; hit parts stop.

## Cost

96 steps/s, 48 stored frames/s, half of CPU threads, loose stones (no `mortar`):

| | 10,000 stones | 100,000 stones |
|---|---|---|
| Time to rest | 13 s film | >20 s (11 moving at 20 s) |
| Compute | 11 s | 286 s for 20 s |
| Disk | 227 MB | 3.2 GB |
| Random single-moment read | 0.6 ms | 8 ms |
| Ground overlap | max 19 mm (7 > 10 mm) | max 42 mm (316 > 10 mm) |
| Stone-stone overlap (med / p99 / max) | 0.2 / 3.2 / 14 mm | 0.3 / 6.8 / 38 mm |
| Moving >1 mm in last s | 0 | 53 |

`mortar` costs 2–3x while breaking (100,000-stone blow + 1st s: 257 s on busy machine). `examples/pile` (10,000 stones, 32 m, `burst` 19, `mortar` 0.7): rests at 13 s, 21 s compute, 221 MB.

**Tolerance:** resting stones move <10 mm in the last second, 0 after; <= 2 cm ground overlap at sharp folds (grid cell = half median stone edge).

## Limits

- Ground sampled once at `at`; later field motion is ignored.
- `simulate` must be the last node.
- Film operators cannot move simulated pieces (`bake.film_operator`); value-only operators (e.g. heat) run alongside if they never read place (`bake.value_reads_place`).
- Low `burst` or high `mortar` can leave a tower standing or jammed.
- Pull and shear break joints, not compression.
- Bit-identity proven on one machine; across CPUs copy the cache instead of re-baking.
- GPU field sampling may differ in the last bit on another GPU (existing caches stay valid).
- At 100,000 stones a few creep past 20 s; baking stops at 20 s or `seconds` and reports `moving`.
- Stones do not shatter or float.

## Water splash and smoke

Unbuilt; estimated unless marked measured.

**Water** (dark water from afar: rings, drop crown, broken mirror):

| Option | Design & sources | Cost | Verdict |
|---|---|---|---|
| Hit-table rings & drops | Sum waves in water normal + ballistic points. Pure function of time, no store | Few MB table; 2M points = 1.2 ms/frame (measured, Q9) | **Yes, first** |
| Real water (FLIP/MPM) | GPU particles + per-frame surface. nexus MPM (Apache-2.0) non-deterministic; SPlisHSPlasH & salva CPU-only | 2M @ 24 fps = 576 MB/s positions + surface & look | **No**, until close-up pouring/breaking |

**Smoke and dust** (larger gap: falling tower without dust reads as a model):

| Option | Design & sources | Cost | Verdict |
|---|---|---|---|
| Hit-table dust | Hard hits emit points + expanding `film_air` cloud | Same as fog, no store | **Yes, first** |
| Real smoke | Custom GPU 128x128x96 grid, semi-Lagrangian + pressure (textbook, no foreign code), pushed by stones, bounded by field | 16-bit = 3.1 MB/frame, 75 MB/s; fits current cache; fog pass reads grid | **Second**, hero shots only |

**Next:** `rendom bake` writes `<object>.hits.<digest>.rtab` (`tick` from fall start, `place`, `strength` N·s, `speed` m/s, `stone`). Build rings, drops and dust from it first, hero-shot smoke second if needed, real water last.
