# Wind and Cloth

One field moves air in world metres per second. Skinned cloth reacts to air, weight, contacts and the character's own movement.

## Example

```text scarf.gltf
{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"children":[1,2]},{"mesh":0,"skin":0},{"name":"scarf_0","translation":[0.0,3.6,0.0],"children":[3]},{"name":"scarf_1","translation":[0.0,-0.867,0.0],"children":[4]},{"name":"scarf_2","translation":[0.0,-0.867,0.0],"children":[5]},{"name":"scarf_3","translation":[0.0,-0.867,0.0]}],"skins":[{"joints":[2,3,4,5],"inverseBindMatrices":4}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":3,"material":0}]}],"materials":[{"doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[0.74,0.2,0.12,1],"metallicFactor":0,"roughnessFactor":0.82}}],"accessors":[{"bufferView":0,"componentType":5126,"count":8,"type":"VEC3","min":[-0.45,1.0,-0.22],"max":[0.45,3.6,0.22]},{"bufferView":1,"componentType":5121,"count":8,"type":"VEC4"},{"bufferView":2,"componentType":5126,"count":8,"type":"VEC4"},{"bufferView":3,"componentType":5123,"count":18,"type":"SCALAR"},{"bufferView":4,"componentType":5126,"count":4,"type":"MAT4"}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":96},{"buffer":0,"byteOffset":96,"byteLength":32},{"buffer":0,"byteOffset":128,"byteLength":128},{"buffer":0,"byteOffset":256,"byteLength":36},{"buffer":0,"byteOffset":292,"byteLength":256}],"buffers":[{"byteLength":548,"uri":"data:application/octet-stream;base64,ZmbmvmZmZkCuR2G+ZmbmPmZmZkCuR2E+Zmbmvu/uLkCuR2G+ZmbmPu/uLkCuR2E+Zmbmvu/u7j+uR2G+ZmbmPu/u7j+uR2E+ZmbmvgAAgD+uR2G+ZmbmPgAAgD+uR2E+AAAAAAAAAAABAAAAAQAAAAIAAAACAAAAAwAAAAMAAAAAAIA/AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAQADAAAAAwACAAIAAwAFAAIABQAEAAQABQAHAAQABwAGAAAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAABmZmbAAAAAAAAAgD8AAIA/AAAAAAAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAAAAAAAAAA7+4uwAAAAAAAAIA/AACAPwAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAO/u7r8AAAAAAACAPwAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAIC/AAAAAAAAgD8="}]}
```

```json scene
{"schema":"rendom.scene/1","name":"wind_demo","frame":[1920,1080],"seed":1,"wind":{"direction":26,"speed":20,"gust_size":16,"gust_strength":0.65,"turbulence":0.45},"objects":[{"name":"ground","class":"stage","size":[120,120,0.2],"at":[0,0,-0.1],"look":"floor","build":{"kind":"plane"}},{"name":"scarf","class":"free","size_reason":"cloth","size":[0.9,0.44,2.6],"at":[-1.8,0,2.6],"hangs":"wind","build":{"kind":"mesh","file":"scarf.gltf","digest":"08e65a584c945c24e06ec45426c134a9dbe43ee22f8a7fe593dda6ff9ad1d9c5"}}],"looks":{"floor":{"kind":"material.plain","values":{"colour":[0.28,0.36,0.2],"roughness":[0.92]}},"sun":{"kind":"light.key","values":{"direction":[-0.78,-0.38,0.48],"colour":[1,0.88,0.68],"strength":[3.2]}},"sky":{"kind":"light.sky","values":{"low":[0.82,0.88,0.96],"high":[0.24,0.46,0.76],"fill":[0.2,0.24,0.28]}}},"shots":[{"name":"s1","from":0,"to":3,"shutter":0,"camera":[{"at":0,"pos":[1.4,-15.5,3.4],"target":[1.4,0.5,4],"vfov":35}]}]}
```

```json time
{"rate": [24, 1], "end": 144000, "strikes": {}}
```

```sh gpu
rendom model tree --kind spruce --seed 7 --height 8.5 --out raw.glb
rendom model foliage raw.glb --kind tree --wood spruce --stiffness 0.55 --out spruce.glb
rendom scene mesh add tree spruce.glb height=8.5 at=[3.8,2,4.25] hangs=root --by anna
rendom scene cloth add scarf banner bones=scarf_0,scarf_1,scarf_2,scarf_3 kind=heavy_wool --by anna
rendom frame --scene scene.json --at 1.5 --quality fast_half --out out/wind.png
```

## Five values

- Wind presets include `calm`, `breeze`, `windy_ridge`, `storm`, `ridge_gust` and `dust_devil`.
- Use `scene wind show`, `set`, `key at=SECONDS` or `rm`. Key `speed`, `direction` (degrees +X toward +Y) and `gust_strength`.
- Set `gust_size` in metres, `irregularity` for drift and `turbulence` for small swirls.
- Use `scene cloth show OBJ` for bones and `add OBJ --auto` for coat and scarf chains.
- Use `scene cloth set`, `setup coat_width=` or `dress OBJ clip= direction= stream= coat_width=` to tune weight, drag, streaming, lag and coat width.

A `gust_front` takes `position`, `direction`, half-`width`, `speed` and `strength`. A `vortex` takes `position`, `axis`, `radius`, `height`, `spin`, `pull`, `lift` and position `keys`.

In `wind.sources` use `{"kind":"shelter","of":"wall"}` for its lee or `{"kind":"wake","of":["sill_a","sill_b"],"strength":2.5}` for a rise. `drift`, `puff` and `sway` inherit wind. `air.cold_fog` has `height` and `dense`. `film.fog_ground` takes rigid meshes that translate together.

`calm` means still air. Each cut has two seconds of run-up by default (`build.cloth_setup.preroll`).
`links` runs at 120 Hz. Override body contact with `build.cloth_setup.capsules` entries of `from`, `to` and `radius` (m).
`build.cloth_setup.kind: "sheet"` runs at 60 Hz with surface drag and mesh contact. Set `RENDOM_CLOTH_CACHE_BYTES=0` to skip its disk cache.
The floor is Z = 0 or the wind's `ground`. For sheets, list boxes and closed meshes with outward faces in `build.cloth_setup.touch`.

Set `build.hang` to `{"from":"hand_R","at":[0,0,0],"joint":"lamp"}` for a held lamp. Give it a rigid leaf joint at the handle. `at` is the grip in the holding joint's local engine axes.
Set `mass` (0.65 kg) and `drag_area` (0.035 m²). `grip` sets wrist filtering and friction: 0 hangs freely, 1 holds normally, up to 4 holds tighter. The mesh holds the end pose.
Add `"light":{"look":"flame","at":[0,0,-0.12]}` inside `hang` for a `light.small` look. This offset is in the lamp joint's local engine axes.

For ropes, chains and free sheets, see `rendom guide tables`.

## Picture

Run `rendom guide wind --picture` to write `wind.png` (a crimson cloth banner and a spruce bent in strong wind).

## Usual mistake

- List each chain bone in its physical order. Many rigs put all the scarf bones under one collar.
