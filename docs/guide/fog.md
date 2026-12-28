# Fog and Mist

Add low ground mist, distance haze, cloud bands, and backlit air around the scene under `"looks"`.

## Example

```sh gpu
rendom scene new --name fog_demo --by anna
rendom scene add keep class=tower size=[10,10,20] on=ground --by anna
rendom scene set looks.fog.preset ground_mist looks.fog.values.height 6 looks.fog.values.patch_size 5 --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `looks.fog.values.dense` (default `0.02`, `1/m`): ground mist density — `0` off, `0.02` light veil, `0.06` thick mist around tower feet.
- `looks.fog.values.height` & `floor` (defaults `2.5` m, `0` m): `floor` is ground Z height in metres; `height` is how high mist rises.
- `looks.fog.values.haze` (default `0.0004`, `1/m`): distance veil everywhere — `0.0004` crisp air, `0.003` softens far backgrounds while near towers stay sharp.
- `looks.fog.values.patches` & `patch_size` (defaults `0.6`, `18` m): `patches` (`0` smooth, `0.9` wispy) needs `patch_size` smaller than the subject (`6` m).
- `looks.fog.values.key` & `forward` (defaults `1`, `0.45`): `key` sets mist brightness (`0` dark, `1.5` lit); `forward` (`0` even, `0.8` backlit glow towards the light).

Fog acts scene-wide (at most one `air.fog`). Patches and bands follow scene wind unless `drift` or `drift_way` overrides them. Axes: `[right, away from the camera, up]` metres. For 3D valley fog, clouds, and blown sand ribbons in fast renders, see `rendom guide air`. All values: `rendom guide list materials fog` and `rendom guide list presets`.

## Picture

Run `rendom guide fog --picture` to write `fog.png` from the example above (uneven ground mist around the foot of the tower, clear top, and hazy horizon).

## Usual mistake

- Raising `patches` without shrinking `patch_size` (default `18` m): patches wider than the tower look like a smooth layer (`look.twice` if doubled).
