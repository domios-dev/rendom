# Models from Pictures

Turn a turnaround sheet or raw scan into a closed model with de-lit colour and high-frequency normal relief.

## Example

```sh
rendom model part add block.json stone hewn --size 0.5,0.4,0.4 --bevel 12mm --out raw.glb
rendom model clean raw.glb --out clean.glb --triangles 1200 --resolution 40
rendom model unwrap clean.glb --out uv.glb --layout layout.png --size 256
rendom model views uv.glb --out views --size 256 --cameras 6
rendom model paint uv.glb --view front=views/front.png --maps maps --size 256 --out p.glb --raking-sheet raking.png
```

```json expect
{"ok": true, "command": "model paint", "data": {"file": "p.glb"}}
```

## Five values

- `model views-in`: cuts a turnaround sheet on green ground into calibrated views and checks cross-view heights.
- `model from-views`: builds a closed, star-free mesh by visual hull (`--method hull`) or fitted skeleton (`--method skeleton`).
- `model clean`: re-surfaces any raw heavy mesh into a closed, manifold model near a target triangle budget.
- `model views` and `model paint`: project painted views with IoU checking, warping, de-lighting, high-frequency normals and geometry AO.
- `model raking`: renders a four-side grazing light sheet to verify normal polarity and fine relief direction.

## Picture

Run `rendom guide from-pictures --picture` to write `from-pictures.png` (four-side raking-light check sheet from the example above).

## Usual mistake

- Taking broad form from a generated normal map or baking shadows into colour: keep broad form from the mesh and de-light.
