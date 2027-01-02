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

## Five values

- Run `rendom act show box` for arrival, geometry left out or held at its last known pose, and warnings about later obstacles.
- Without `by`, the walker can detour. `by` fixes waypoints. `act.blocked` names a proved obstruction. Defaults are `stop=0` and `pace=1.4`.
- Use `to_lamp.starts` and `to_lamp.ends` in light tracks or camera keys. A look follows its named target. Walking controls the feet during its act.
- Use `scene act set`, `rm` and `list` to edit the line. `--dry-run` checks the change before writing.
- `rendom act keep` pins rows. An edit or engine update can make them stale. Run it again to replace them.

`rendom scene act add afloat boat float_on pool from=0 --by anna` holds the boat's heading and fits its middle to the water under four corners. Put the whole hull over wet water. The act lasts until the next authored move or the end of the film.

## Picture

Run `rendom guide acts --picture` to write `acts.png`. The two views show the box before and after the glide.

## Usual mistake

- Keying the destination at `to_lamp.starts` can make a circle. Use a clock strike, or key the change at `to_lamp.ends`.
