# Motions and Operators

Move any box, group, part, repeat, or stone wall by one command as a pure function of film time.

## Example

```sh gpu
rendom scene new --name motion_demo --by anna
rendom scene add keep class=tower size=[8,8,16] on=ground --by anna
rendom scene motion add keep arrival land=1.0 flight=0.8 from=[18,-4,14] spin=[0.6,1.2,-0.8] --by anna
rendom scene motion show keep
rendom sheet --at 0.35,0.7,1.0 --out out/motion.png
```

```json expect
{"ok": true, "command": "sheet", "data": {"file": "out/motion.png"}}
```

## Five values

- `scene motion add TARGET OP`: adds motion (`arrival`, `hang`, `strike`, `stop`, `fall`, `swap`, `grow`, `noise`) to a box, group, part, repeat, or table.
- `land` / `at` (required): strike or seconds when motion stops dead (`arrival`, `strike`, `swap`, `grow`) or starts (`hang`, `stop`, `fall`).
- `flight` & `power` (`arrival` defaults `0.62` s, `2.2`): travel span and curve (`1` even, `> 1` whips hard, `< 1` eases).
- `from`, `spin`, `spread`: `from` in `[right, away from the camera, up]` metres from rest; `spin` in rad; `spread` staggers groups or stones.
- `scene motion show` / `set` / `rm`: checks moving frames and visibility, edits `keep.fly.flight 0.5`, or removes nodes (`fall.floor` default `0` m).

What is there already: `rendom scene show` and `rendom scene motion show`. All 8 operators and table attributes (`extra`, `inputs`, `anchor_place`, `anchor_turn`, `pattern_offset`, `rest_radius`, `film.operators`): `rendom guide list operators` and `rendom help scene motion`.

## Picture

Run `rendom guide motions --picture` to write `motions.png` from the example above (the tower spinning in from the right and stopping dead at `1.0 s`).

## Usual mistake

- Starting a flight inside the frame or never entering it (`motion.start_in_frame`, `motion.never_seen`), or omitting `land`/`at` (`operator.parameter`).
