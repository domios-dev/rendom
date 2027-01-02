# Camera and Shots

Frame a subject by screen wishes or move the camera along keyframes inside non-overlapping shots.

## Example

```sh gpu
rendom scene new --name framing --by anna
rendom scene add keep class=tower size=[10,10,30] on=ground --by anna
rendom scene set s1.camera "{}" s1.camera.eye_z 14 s1.camera.vfov 34 s1.camera.want.keep.height 55 --by anna
rendom scene set s1.camera.round 30 --by anna
rendom frame --scene scene.json --at 0f
```

```json expect
{"ok": true, "command": "frame", "data": {"frame": 0, "check": {"verdict": "pass"}}}
```

## Five values

- `s1.camera.want.<name>.height` / `x`: screen height (`0..100`) and horizontal centre (`0` left, `50` middle, `100` right); `s1.camera.want.horizon_y` (default `45`).
- `s1.camera.round` (default `0` deg): `0` straight front, `+30` walks right for three-quarter view, `-30` walks left.
- `s1.camera.eye_z`: camera height in `[right, away from the camera, up]` metres (`2` eye level, `14` high overview).
- `s1.camera.vfov`: vertical lens angle in degrees (required on wish cameras; `24` telephoto, `34` natural, `55` wide).
- `s1.shutter` (default `0`): motion-blur share per frame (`0` sharp freeze, `0.5` filmic blur).

For keyframe cameras, put `set s1.camera [{"at":0,"pos":[0,-12,4],"target":[0,0,2],"vfov":34}]` in a file and run `rendom scene apply cam.txt --by anna` instead of quoting JSON inline. Keep camera `pos` above terrain height so the lens clears sculpted land (`rendom probe` checks obstructions). Check where wishes land: `rendom camera solve s1`. `ease` shapes the stretch after its key: to stand and then move, repeat the first key where the move begins and give it `"ease":"smooth"`. Keyframes (`pos`, `target`, `ease`, `focus`, `aperture`, `shift`, `from`, `to`): `rendom help camera solve`.

## Picture

Run `rendom guide camera --picture` to write `camera.png` from the example above (the 30 m tower at 55% frame height from a 30-degree angle).

## Usual mistake

- Setting `s1.camera.eye_z` on a keyframe camera (`scene.unknown_key`): reset to wishes first with `s1.camera "{}"` in the same command (`wishes_kept`, `cut_by_the_edge`).
