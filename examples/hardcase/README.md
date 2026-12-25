# The hard case

The finished tower at night, 100,000 stones in flight around it and 2,000,000 lit grains of dust, 48 frames of 1080x1920.
It is the test of the owner's needs 2 and 5, not a shot of the film.

```sh
python examples/hardcase/make_hardcase.py                    # needs numpy; writes the scene, tables/ and shaders/, all left out of git
rendom render final --scene examples/hardcase/hardcase.scene.json --out out/hardcase
rendom export clip --scene examples/hardcase/hardcase.scene.json --dir out/hardcase --quality final
```

- `--stones N --points N` makes the same with other numbers, to find the limits.
- `--still` leaves out the stones and lets the dust rest; only the camera moves. The brightness of the dust may not change.
- `cargo run --release -p rendom-dust --example measure_dust -- examples/hardcase/hardcase.scene.json` gives the time of each pass and the memory; alone on the card.

Light: moon and rim are weak, the panes strong (`cast` 16), so that the dust near the windows is warm. The wide lens opening
turns grains before and behind the tower into soft discs; without it two million equal dots look like noise, not like air.

## Measured

Alone on an RTX 4090, 25 December 2026, final: 1080x1920, 32 samples with `focus`, `soften` and `calm_water` at 1. Median and 95th percentile of 22 frames, after two to warm up. "In all" is the memory of the whole program on the card; per hour is the drawing alone, without writing files.

| Scene | Frame on the card | By the clock | In all | Per hour |
|---|---|---|---|---|
| 100,000 stones and 2,000,000 grains | 849 / 926 ms | 964 ms | 2,467 MB | 3,736 |
| 100,000 stones, no dust | 688 / 760 ms | 742 ms | 2,012 MB | 4,853 |
| 300,000 stones, no dust | 688 / 758 ms | 742 ms | 2,116 MB | 4,853 |
| 1,000,000 stones, no dust | 566 / 581 ms | 621 ms | 2,472 MB | 5,797 |
| 100,000 stones and 8,000,000 grains | 883 / 937 ms | 939 ms | 3,428 MB | 3,836 |

What the dust costs in a frame, next to the rough numbers of `docs/measurements.md`, question 9 (16 samples, four pixels for each grain, no water, no lens):

| Pass | 2,000,000 grains | 8,000,000 grains | Rough, 2,000,000 |
|---|---|---|---|
| light and its shadow ray (`dust.light` without the ray) | 0.7 ms | 2.6 ms | 0.33 ms |
| `dust.draw`: soft discs and strokes, lens blur | 61.9 ms | 95.2 ms | 1.5 ms |
| `dust.draw in water` and `dust.water` | 54.6 ms | 75.4 ms | not measured |
| moving stones and grains (`move`) | 3.5 ms | 11.4 ms | 0.6 ms, stones alone |
| memory of the dust | 455 MB | 1,416 MB | 41 MB |

A grain with a real footprint, drawn as a stroke and blurred by the lens, costs forty times a grain of four pixels. A million stones are quicker than a hundred thousand: `trace` and `shadow` take 333 instead of 511 ms, probably because near stones hide what lies behind them. What they cost by themselves is as question 9 said, some 2 ms for each sample: `build` 37 ms and `move` 4 ms a frame, against 5 and 1 ms for a hundred thousand.

**Limits.** All of this fits: a million flying stones take 2.5 of 24.5 GB. The next borders are in the engine and not in the card:

- grains: 8,388,480 in one object, for the card starts at most 65,535 groups of 128 at once; two objects make twice as many;
- stones: 16,777,216 in all, the 24 bits of a number in the ray structure; time grows with `build` and `move`, about 40 ms a frame for each million that flies;
- beyond: stones that have landed go into a structure of their own that is not built again, so only the flying ones count.
