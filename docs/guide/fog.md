# Fog and Mist

Add low ground mist, distance haze, cloud bands, and backlit air around the scene under `"looks"`.

## Example

```sh
rendom scene new --name fog_demo --by anna
rendom scene add keep class=tower size=[10,10,20] on=ground look=earth --by anna
rendom scene set looks.fog.preset ground_mist looks.fog.values.dense 0.05 looks.fog.values.height 4 looks.fog.values.floor 0 looks.fog.values.haze 0.0025 looks.fog.values.patches 0.9 looks.fog.values.patch_size 6 looks.fog.values.key 1.4 --by anna
```

```json expect
{"ok": true, "command": "scene set", "data": {"rev": 3, "check": {"failed": 0}}}
```

## Five values

- `dense` (default `0.02`, `1/m`): mist thickness at its foot — at 50 m camera distance, `0.02` is a light veil and `0.05`–`0.07` wraps tower feet thickly (`0` off).
- `height` & `floor` (defaults `2.5 m`, `0 m`): `floor` is ground/water height in `[right, away from the camera, up]` metres; `height` is how high the mist rises before fading out so tops stay clear.
- `haze` (default `0.0004`, `1/m`): even distance veil everywhere — `0.0004` crisp air, `0.002`–`0.004` softens 100–200 m backgrounds while keeping a 50 m tower sharp.
- `patches` & `patch_size` (defaults `0.6`, `18 m`): `patches` (`0` smooth layer, `0.9` broken wisps) needs `patch_size` smaller than your subject (`6 m` for an 8–10 m tower; `18 m` looks smooth across one tower).
- `key` & `forward` (defaults `1`, `0.45`): how brightly key and rim lights glow in mist (`0` dark fog, `1.5` luminous mist; `bands` adds higher cloud strips, `dawn_colour` follows `sky.dawn`).

What is there already (heights and looks): `rendom scene show`. All values and presets: `rendom guide list materials fog` and `rendom guide list presets`.

## Picture

Run `rendom guide fog --picture` to write `fog.png` from the example above (uneven drifting mist around the foot of the tower, clear top, and hazy distant horizon).

## Usual mistake

- Raising `patches` without shrinking `patch_size` (default `18 m`): patches wider than the tower look like a smooth layer.
- Setting `floor` / `height` wrong for the scene's Z height, or adding a second `air.fog` (`look.twice`): check heights and existing looks with `rendom scene show`.
