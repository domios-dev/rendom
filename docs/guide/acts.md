# Send a Thing Somewhere

Give a thing an act in one line and use its arrival to time the rest of the film.

## Example

```sh
rendom scene new --name arrival --by anna
rendom scene set frame '[960,540]' s1.camera.0.pos '[1.1,-4,2.4]' s1.camera.0.target '[1.1,0,0.3]' --by anna
rendom scene add box class=block size=[0.6,0.6,0.6] on=ground at=[0,0] --by anna
rendom scene add lamp class=block size=[0.24,0.24,0.9] on=ground at=[2.2,0] --by anna
rendom scene act add to_lamp box walk_to lamp from=0 stop=0.9 --by anna
```

```json expect
{"ok":true,"command":"scene act add"}
```

For a person, copy `examples/desert/traveller_far.glb` to an empty folder as `traveller.glb`. Its clips are 0 (`stand`) and 1 (`walk`).

```bash
rendom scene new --name crossing --by anna
rendom clock set end 8 --by anna
rendom scene set s1.to 8 s1.camera.0.pos '[1,-5,1.5]' s1.camera.0.target '[1,0,0.9]' --by anna
rendom scene mesh add traveller traveller.glb class=person height=1.967 on=ground at=[0,0] yaw=90 --by anna
rendom scene act add crossing traveller walk_to '[2.1,0,0.9835]' from=0 --by anna
rendom act show traveller
rendom sheet --at 2.5,2.75,3,3.25 --quality fast_half --out out/strides.png
```

The traveller faces −Y at yaw 0 and +X at yaw 90. For a sharp change of direction, the walker takes small turning steps.

A rig takes its pace from the clip by default. Set `pace=1.2` for 1.2 metres per second. The walk lengthens the stride and quickens the steps. If the rig cannot reach that pace, the refusal gives its limit.

## Five values

- Run `rendom act show box` for arrival, geometry left out or held at its last known pose, and warnings about later obstacles.
- Without `by`, the walker can detour. `by` fixes waypoints. `act.blocked` names an obstruction. The stop distance defaults to zero.
- Use `to_lamp.starts` and `to_lamp.ends` in light tracks or camera keys. A look follows its named target. Walking controls the feet during its act.
- Use `scene act set`, `rm` and `list` to edit the line. `--dry-run` checks the change before writing.
- `rendom act keep` pins rows. An edit or engine update can make them stale. Run it again to replace them.

Walk knobs (scene JSON, `actor:walk_to` script, `scene act add` or `set`): `stride` (m, from clip and `pace`), `cadence` (steps/s, from clip and `pace`), `crouch` (m, auto or `0` off), `turn_rate` (deg/step, `30`), `body_lead` (deg, `30`), `reaim_limit` (swing share, `0.60`), `toe_clearance` (m, `0.008`). At brisk paces (0.8–1.6 m/s), a robed body needs cloth (`rendom guide walk`).

`rendom scene act add afloat boat float_on pool from=0 --by anna` holds the boat's heading and fits its middle to the water under four corners. Put the whole hull over wet water. The act lasts until the next authored move or the end of the film.

## Picture

Run `rendom guide acts --picture` to write `acts.png` with four frames from the middle of the traveller's walk.

## Usual mistake

- Keying the destination at `to_lamp.starts` can make a circle. Use a clock strike, or key the change at `to_lamp.ends`.
