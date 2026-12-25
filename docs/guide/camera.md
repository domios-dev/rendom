# Camera and Shots

Frame a subject by screen wishes or move the camera along keyframes inside non-overlapping shots.

## Example

```sh
rendom scene new --name framing --by anna
rendom scene add keep class=tower size=[10,10,30] on=ground --by anna
rendom scene set s1.camera '{"eye_z":14,"vfov":34,"round":30,"want":{"keep":{"height":55,"x":50},"horizon_y":62}}' --by anna
rendom camera solve s1
```

```json expect
{"ok": true, "command": "camera solve", "data": {"shot": "s1", "pos": [0, 0, 0], "target": [0, 0, 0], "vfov": 34, "wishes": [{"what": "keep.height", "asked": 55, "got": 55}]}}
```

## Five values

- `want.<name>.height` / `x`: how tall (`0..100`) and where left-to-right (`0` left, `50` centre, `100` right) one object or group sits; `horizon_y` places the horizon from the top (`45` default).
- `round`: degrees the camera walks around the subject (`0` straight front, `35` three-quarter view to the right, un-hiding things behind).
- `eye_z`: camera height in metres (`2` human eye looking up; `18` elevated look down).
- `vfov`: vertical lens angle in degrees (`24` tight telephoto, `34` natural, `55` wide dramatic).
- `shutter`: motion blur share per frame (`0` sharp freeze, `0.5` filmic motion blur).

All values (keyframe array `[{"at","pos","target","vfov","ease"}]`, `focus`, `aperture`, `shift`, extra shots `from`/`to`): `rendom help camera solve` and `rendom guide time`.

## Picture

Run `rendom guide camera --picture` to write `camera.png` from the example above (the tower filling 55% of frame height from a 30-degree three-quarter angle).

## Usual mistake

- Scaling an object and seeing it stay the same size on screen (`wishes_kept`): the wish camera backed up; raise `want.<name>.height` too, or use keyframe `pos`/`target`.
- Cropping a wide subject left/right in 9:16 portrait (`cut_by_the_edge` or `camera.no_answer`): lower `height`, remove `horizon_y` (`null`), or widen `vfov`; verify with `rendom probe`.
