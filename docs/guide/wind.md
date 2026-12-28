# Wind and Cloth

One field moves air in world metres per second. Skinned cloth reacts to air, weight, contacts and the character's own movement.

## Example

```text ribbons.gltf
{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"children":[1,2,3,4,5]},{"mesh":0,"skin":0},{"name":"wool_0","translation":[-0.4,1.9,0]},{"name":"wool_1","translation":[-0.4,1.4,0]},{"name":"scarf_0","translation":[0.4,1.9,0]},{"name":"scarf_1","translation":[0.4,1.4,0]}],"skins":[{"joints":[2,3,4,5],"inverseBindMatrices":5}],"meshes":[{"primitives":[{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":3,"material":0},{"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":4,"material":1}]}],"materials":[{"doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[0.4,0.15,0.06,1],"metallicFactor":0}},{"doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[0.05,0.5,0.5,1],"metallicFactor":0}}],"accessors":[{"bufferView":0,"componentType":5126,"count":12,"type":"VEC3","min":[-0.55,1.0,0],"max":[0.55,1.9,0]},{"bufferView":1,"componentType":5121,"count":12,"type":"VEC4"},{"bufferView":2,"componentType":5126,"count":12,"type":"VEC4"},{"bufferView":3,"componentType":5123,"count":12,"type":"SCALAR"},{"bufferView":4,"componentType":5123,"count":12,"type":"SCALAR"},{"bufferView":5,"componentType":5126,"count":4,"type":"MAT4"}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":144},{"buffer":0,"byteOffset":144,"byteLength":48},{"buffer":0,"byteOffset":192,"byteLength":192},{"buffer":0,"byteOffset":384,"byteLength":24},{"buffer":0,"byteOffset":408,"byteLength":24},{"buffer":0,"byteOffset":432,"byteLength":256}],"buffers":[{"byteLength":688,"uri":"data:application/octet-stream;base64,zcwMvzMz8z8AAAAAAACAvjMz8z8AAAAAzcwMvzMzsz8AAAAAAACAvjMzsz8AAAAAzcwMvwAAgD8AAAAAAACAvgAAgD8AAAAAAACAPjMz8z8AAAAAzcwMPzMz8z8AAAAAAACAPjMzsz8AAAAAzcwMPzMzsz8AAAAAAACAPgAAgD8AAAAAzcwMPwAAgD8AAAAAAAAAAAAAAAABAAAAAQAAAAEAAAABAAAAAgAAAAIAAAADAAAAAwAAAAMAAAADAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAACAAEAAQACAAMAAgAEAAMAAwAEAAUABgAIAAcABwAIAAkACAAKAAkACQAKAAsAAACAPwAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAgD8AAAAAzczMPjMz878AAAAAAACAPwAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAM3MzD4zM7O/AAAAAAAAgD8AAIA/AAAAAAAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAAAAAAAAAAAAAACAPwAAAADNzMy+MzPzvwAAAAAAAIA/AACAPwAAAAAAAAAAAAAAAAAAAAAAAIA/AAAAAAAAAAAAAAAAAAAAAAAAgD8AAAAAzczMvjMzs78AAAAAAACAPw=="}]}
```

```json scene
{
  "schema": "rendom.scene/1", "name": "wind_demo", "frame": [1080, 1920], "seed": 1,
  "objects": [
    {"name": "ground", "class": "stage", "size": [40, 40, 0.2], "at": [0, 0, -0.1], "look": "floor", "build": {"kind": "plane"}}
  ],
  "looks": {
    "floor": {"kind": "material.plain", "values": {"colour": [0.09, 0.12, 0.16]}},
    "sun": {"kind": "light.key", "values": {"direction": [-0.5, -0.6, 0.62], "strength": 2.5}}
  },
  "shots": [{"name": "s1", "from": 0, "to": 2, "shutter": 0, "camera": [{"at": 0, "pos": [0, -4.5, 0.6], "target": [0, 0, 0.45], "vfov": 30}]}]
}
```

```json time
{"rate": [24, 1], "end": 96000, "strikes": {}}
```

```sh gpu
rendom scene mesh add ribbons ribbons.gltf height=0.9 on=ground --by anna
rendom scene cloth add ribbons wool bones=wool_0,wool_1 kind=heavy_wool --by anna
rendom scene cloth add ribbons scarf bones=scarf_0,scarf_1 kind=light_scarf --by anna
rendom scene wind set breeze direction=80 --by anna
rendom frame --at 0f
```

## Five values

- Wind presets include `calm`, `breeze`, `windy_ridge`, `storm`, `ridge_gust` and `dust_devil`. Use `scene wind show`, `set`, `key at=SECONDS` and `rm`.
- Key `speed`, `direction` and `gust_strength`. Direction is degrees from +X toward +Y. Turns blend direction vectors while gusts travel continuously.
- `gust_size` is metres. `irregularity` changes the drift of the pattern over time. `turbulence` sets the strength of the small swirls.
- Cloth bones are ordered from root to tip. Use `scene cloth show OBJ` for names and `add OBJ --auto` for named coat and scarf chains.
- Tune `weight` (kg/m²), `width` (m), `drag`, `damping` (1/s), `stiffness` (1/s²) and `friction` using `scene cloth set OBJ NAME`.

A `gust_front` starts at `position`. Set `direction` in degrees, half-`width` in metres, and `speed` and `strength` in m/s. A `vortex` takes `position`, `axis`, `radius`, `height`, `spin`, `pull`, `lift` and position `keys`.

In `wind.sources`, `{"kind":"shelter","of":"wall"}` calms the lee of a fixed solid. `drift`, `puff` and `sway` inherit the scene wind unless they set `wind` themselves.

For a bolder rise, use `{"kind":"wake","of":["sill_a","sill_b"],"strength":2.5}` and `air.cold_fog` with `height:0.6, dense:1.9`. `height` sets depth, `dense` sets density. Set `film.fog_ground` to rigid meshes sharing a translation.

`calm` runs cloth in still air. Each cut starts a fresh history with two seconds of run-up. Change it with `build.cloth_setup.preroll`.

The default `links` solver moves the cloth chains at 120 Hz. Override its body contact with `build.cloth_setup.capsules` entries of `from`, `to` and `radius` in metres.

Set `build.cloth_setup.kind` to `"sheet"` for cloth that bends across its surface at 60 Hz. The sewn edge follows the rig. The sheet uses the posed mesh for contact and takes wind pressure and drag along its faces. Its history is reused from disk for matching inputs. Set `RENDOM_CLOTH_CACHE_BYTES=0` to disable this cache.

Cloth rests on the floor at Z = 0 by default, or at the scene wind's `ground` height. Set `build.cloth_setup.touch` to a list of object names to add solid boxes and rigid meshes, for example `["bench"]`. Use closed meshes with outward-facing triangles for contact inside a solid.

## Picture

Run `rendom guide wind --picture` to see two ribbons of different materials.

## Usual mistake

- List each chain bone in its physical order. Many rigs put all the scarf bones under one collar.
