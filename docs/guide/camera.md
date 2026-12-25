# Camera and Shots

Frame a subject by screen wishes or move the camera along keyframes inside non-overlapping shots.

## Example

```sh
rendom scene new --name framing --by anna
rendom scene add keep class=tower size=[10,10,30] on=ground --by anna
rendom scene set s1.camera "{}" s1.camera.eye_z 14 s1.camera.vfov 34 s1.camera.round 30 s1.camera.want.keep.height 55 s1.camera.want.keep.x 50 s1.camera.want.horizon_y 58 --by anna
rendom camera solve s1
```

```json expect
{"ok": true, "command": "camera solve", "data": {"shot": "s1", "pos": [45.0, -78.0, 14.0], "target": [0.0, 0.0, 14.0], "vfov": 34, "wishes": [{"what": "keep.height", "asked": 55, "got": 55}]}}
```

## Five values

- `want.<name>.height` / `x`: screen height (`0..100`) and horizontal centre (`0` left, `50` middle, `100` right) of one object or group; `horizon_y` places the horizon from the top (default `45`).
- `round` (default `0`, `-180..180` deg): `0` straight front, `+30` walks right for a three-quarter view, `-30` walks left.
- `eye_z`: camera height in metres (`[right, away from the camera, up]`; `2` eye level, `14` ~four floors up).
- `vfov` (default `34` deg): vertical lens angle (`24` tight telephoto, `34` natural, `55` wide dramatic).
- `shutter` (default `0`): motion blur share per frame (`0` sharp freeze, `0.5` filmic blur).

What is there already (shot names and current camera): `rendom scene show`. `rendom camera solve SHOT` only answers and changes nothing; `scene set` already takes effect. Keyframes (`pos`, `target`, `ease`, `focus`, `aperture`, `shift`): `rendom help camera solve`.

## Picture

Run `rendom guide camera --picture` to write `camera.png` from the example above (the 30 m tower at 55% of frame height from a 30-degree three-quarter angle).

## Usual mistake

- Setting `s1.camera.eye_z` directly on a keyframe camera (`scene.unknown_key`): reset to a wish object first with `s1.camera "{}"` in the same `scene set` command.
- Scaling an object and seeing it stay the same size on screen (`wishes_kept`) or clipping wide sides (`cut_by_the_edge`): raise `want.<name>.height`, or lower it / remove `horizon_y` (`null`) and verify with `rendom probe`.
