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
