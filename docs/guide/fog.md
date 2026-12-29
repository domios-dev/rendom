# Fog and Mist

Add low ground mist, distance haze, cloud bands, and backlit air around the scene under `"looks"`.

## Example

```text fog.txt
set frame [1920,1080]
set looks.stone.kind material.honey looks.floor.kind material.plain looks.floor.values.colour [0.28,0.32,0.24] looks.floor.values.roughness 0.94 ground.look floor
set looks.sun.kind light.key looks.sun.values.direction [-0.92,0.28,0.18] looks.sun.values.colour [1,0.72,0.38] looks.sun.values.strength 4.0
set looks.sky.kind light.sky looks.sky.values.low [0.92,0.82,0.68] looks.sky.values.high [0.26,0.44,0.68] looks.sky.values.fill [0.16,0.20,0.26]
set looks.fog.kind air.fog looks.fog.values.colour [0.88,0.80,0.68] looks.fog.values.dense 0.026 looks.fog.values.height 6.5 looks.fog.values.haze 0.0042 looks.fog.values.patches 0.78 looks.fog.values.patch_size 7.0 looks.fog.values.key 1.5 looks.fog.values.forward 0.75 looks.fog.values.glow 0.45
add gate_near class=tower size=[10,4,15] at=[-4,10,7.5] hangs=ground look=stone build.kind=field build.shape=arch
add gate_mid class=tower size=[10,4,16] at=[5,42,8] hangs=ground look=stone build.kind=field build.shape=arch
add gate_far class=tower size=[11,4,18] at=[-5,82,9] hangs=ground look=stone build.kind=field build.shape=arch
set s1.camera.0.pos [4,-24,4.8] s1.camera.0.target [0,34,7.6] s1.camera.0.vfov 40
```

```sh gpu
rendom scene new --name fog_demo --by anna
rendom model tree --kind spruce --seed 7 --height 11 --out meshes/spruce.glb
rendom scene apply fog.txt --by anna
rendom scene mesh add tree meshes/spruce.glb height=11 at=[9,18,5.5] hangs=root --by anna
rendom frame --scene scene.json --at 0f --out out/fog.png
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- Starting presets: `ground_mist` for low ground mist, `moonlit_layers` (with `dawn_sky` and `warm_sun`) for dusk depth, `clear_night` for crisp air.
- `looks.fog.values.dense` & `haze`: `dense` `0.015`–`0.026` with `haze` `0.0008`–`0.004` separates depth; `dense` above `0.04` plus `haze` above `0.003` hides subjects.
- `looks.fog.values.height` & `floor` (defaults `2.5` m, `0` m): `floor` is ground Z height in metres; `height` is how high mist rises.
- `looks.fog.values.patches` & `patch_size` (defaults `0.6`, `18` m): `patches` (`0` smooth, `0.9` wispy) needs `patch_size` smaller than the subject (`6`–`8` m).
- `looks.fog.values.key` & `forward` (defaults `1`, `0.45`): `key` sets mist brightness (`0` dark, `1.5` lit); `forward` (`0.75` glows towards side light).

Fog acts scene-wide (at most one `air.fog`). Patches and bands follow scene wind unless `drift` or `drift_way` overrides them. For 3D valley fog, clouds, and blown sand ribbons in fast renders, see `rendom guide air`. All values: `rendom guide list materials fog` and `rendom guide list presets`.

## Picture

Run `rendom guide fog --picture` to write `fog.png` from the example above (stone arches and a spruce receding into side-lit morning fog).

## Usual mistake

- Raising `dense` above `0.04` with `haze` above `0.003` (everything vanishes) or leaving `patch_size` wider than the subject (`look.twice` if doubled).
