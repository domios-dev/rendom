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

- Run `rendom act show box` for start, arrival, position and any geometry omitted when checking the path at the start.
- `by` lists waypoints and defaults to straight. `stop` defaults to zero metres. `pace` defaults to 1.4 m/s. Omitted fields stay omitted.
- Use `to_lamp.starts` and `to_lamp.ends` in light tracks or camera keys. An authored limb target lasts until its first act starts.
- Use `scene act set`, `rm` and `list` to edit the line. `--dry-run` checks the change before writing.
- `rendom act keep` pins rows. Retake after edits. The same build and platform produce the same rows; farm nodes draw frozen rows.

## Picture

Run `rendom guide acts --picture` to write `acts.png`. The two views show the box before and after the glide.

## Usual mistake

- Giving the destination a key at `to_lamp.ends` makes a circle. Give that key its own clock strike.
