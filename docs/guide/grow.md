# Grow: Trees, Vines, and Branching Models

Grow unique trees, vines, roots, and plants as .glb meshes with built-in wind attributes using `rendom model grow` and `rendom model tree`.

## Example

```sh gpu
rendom scene new --name grow_demo --by anna
rendom model grow --like spruce --seed 7 --steps 28 --out meshes/spruce.glb
rendom scene mesh add tree meshes/spruce.glb height=12 on=ground --by anna
rendom scene set s1.camera.0.pos "[0,-24,7]" s1.camera.0.target "[0,0,6]" --by anna
rendom frame --scene scene.json --at 0f --quality fast_half
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `--like NAME` (default `spruce`): built-in growth presets `spruce`, `birch`, `ivy`, `roots`, `coral`, `antlers`, `spiral`, and `crystal`.
- `--seed N` (default `1`) & `--compare GLB`: vary seeds for distinct silhouettes; `--compare` checks 4-view overlap and warns above `0.85`.
- `--spec FILE`, `--steps N`, `--max-nodes N`: pass custom `.grow.json` branch rules and cap skeleton size; `--bones FILE` exports the skeleton.
- `rendom model tree` & `rendom model plant`: build from a chroma-key `--sheet FILE` with `--kind` (`olive`, `spruce`, `pine`, `birch`, `fern`, `grass`, `shrub`).
- Tree shaping flags: `--age` (`0` sapling to `1` ancient), `--height`, `--lean`, `--bare-trunk`, `--sag`, `--tip-up`, `--dead`, and `--fallen`.

Both `rendom model grow` and `rendom model tree` write `rendom.foliage/1` wind attributes into the `.glb`, so scene `wind` sways them automatically. Make three or four distinct seeds, then scatter them across terrain with `rendom scene plant` (`rendom guide plant`). Sink roots slightly into slopes so trunks never float. Full options: `rendom help model grow`, `rendom help model tree`.

## Picture

Run `rendom guide grow --picture` to write `grow.png` from the example above (a seeded spruce grown with `rendom model grow`).

## Usual mistake

- Reusing one seed across a forest or skipping `--compare`: grow three distinct seeds so repeated trees never read as stamps.
