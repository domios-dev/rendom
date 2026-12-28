# Foliage: Wind and Levels of Detail

One command bakes a plant's hierarchical wind map (`_RENDOM_WIND`, `_RENDOM_WIND_PIVOT`, `_RENDOM_WIND_ID`, without touching `COLOR_0`) and its far levels of detail into one self-contained `.glb`. Near twigs carry cut-out leaves, middle clusters merge twigs with kept area, and far crowns turn into prefiltered anisotropic micro-voxels before any card drops below 16 dots across.

## Example

```text plant.gltf
{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],"materials":[{"doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[0.22,0.45,0.18,1],"metallicFactor":0,"roughnessFactor":0.8}}],"accessors":[{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[-0.4,0,0],"max":[0.4,1.8,0]},{"bufferView":1,"componentType":5123,"count":6,"type":"SCALAR"}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":48},{"buffer":0,"byteOffset":48,"byteLength":12}],"buffers":[{"byteLength":60,"uri":"data:application/octet-stream;base64,zczMvgAAAAAAAAAAzczMPgAAAAAAAAAAzczMvmZm5j8AAAAAzczMPmZm5j8AAAAAAAABAAIAAQADAAIA"}]}
```

```sh
rendom model foliage plant.gltf --kind tree --wood larch --voxel-grid 16 --out plant_foliage.glb
```

## Five values

- `--kind` picks the habit (`tree`, `shrub`, `grass`, `fern`, `moss`, `lichen`, `hedge`); `--wood` picks species defaults (`larch`, `spruce`, `pine`, `birch`, `olive`, `fern`, `grass`).
- `--stiffness`, `--trunk-stiffness`, `--bough-stiffness`, `--twig-stiffness`, and `--damping` tune how each level bends and swings on with scene wind (`rendom guide wind`).
- `--flutter-hz` sets leaf tremble speed; `--pale-underside` lifts twisted leaf backs toward the light while keeping every twig card rigid.
- `--voxel-grid` (`8..48`, default `24`) sets far micro-voxel density with conserved projected crown area and smooth dither cross-fade in `fast`.
- `--middle-ratio` sets middle-LOD triangle share (default `0.30`); `model foliage` audits storm edge/area stretch (limit 5%) and card-foot drift (limit 5 mm).

## Picture

Run `rendom guide foliage --picture` to see a larch baked with its wind map and levels of detail.

## Usual mistake

- Never pack wind weights into `COLOR_0`: the engine multiplies `COLOR_0` into albedo. Always use `_RENDOM_WIND` attributes or let `rendom model foliage` write them.
