# Fog and Mist

Add low ground mist, distance haze, cloud bands, and backlit air around the scene under `"looks"`.

## Example

```sh
rendom scene new --name fog_demo --by anna
rendom scene set looks.fog '{"preset":"ground_mist","values":{"dense":0.015,"height":5,"floor":0,"key":0.8,"patches":0.5}}' looks.sun '{"preset":"moonlight","values":{"direction":[-0.25,1.0,0.28],"strength":2.0}}' --by anna
rendom scene add keep class=tower size=[10,10,22] on=ground look=earth --by anna
```

```json expect
{"ok": true, "command": "scene add", "data": {"rev": 3, "check": {"failed": 0}}}
```

## Five values

- `dense`: thickness of ground mist at its foot (`0` clear air, `0.02` light mist, `0.08` thick bank wrapping the base).
- `height` & `floor`: ground/water height (`floor: 0`) and how many metres high the mist rises before fading out.
- `haze`: even distance veil everywhere (`0` sharp far hills, `0.004` far towers fade softly into the sky).
- `key`: how brightly key and rim lights glow in the mist (`0` flat dark fog, `2.5` luminous backlit veil).
- `patches`: unevenness of the mist (`0` smooth layer, `0.6` drifting wisps; `bands` adds higher strips, `dawn_colour` follows `sky.dawn`).

All values (`colour`, `patch_size`, `bands`, `drift`, `forward`, `halo`, `far`): `rendom guide list materials fog`.

## Picture

Run `rendom guide fog --picture` to write `fog.png` from the example above (luminous low mist pooling around the foot of the tower).

## Usual mistake

- Setting `dense > 0` and seeing clear air: check `floor` and `height` against your scene's Z height (`floor: 0, height: 2` stays below `z = 2 m`).
- Adding two `air.fog` entries (`look.twice`): at most one `air.fog` per scene.
