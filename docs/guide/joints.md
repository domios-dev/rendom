# Joint Tables onto a Skeleton

Fit a rigged `.glb` to world-space joint positions, lock feet to ground, and bake a clip with `rendom retarget joints`.

## Example

```text motion.json
{"names":["pelvis","torso","head"],"parents":[null,0,1],"times":[0.0,0.5],"people":[{"positions":[[[0,0,0.9],[0,0,1.2],[0,0,1.5]],[[0,0.1,0.9],[0,0.1,1.2],[0,0,1.5]]]}]}
```

```sh
rendom retarget joints motion.json --to actor.glb --out actor_motion.glb --person 0
```

```json expect
{"ok": true, "command": "retarget joints", "data": {"clip": "joints"}}
```

## Five values

- `motion.json`: `names`, zero-based `parents` (pelvis first, main child first), `times` (s), and `people[N].positions` in engine metres (Z up).
- `--map FILE`: remaps names (`"bones":{"hip":"pelvis","dup":null}`), local `"markers"`, `"root"`, and `"pose":{"clip":"grip","time":0}` for unmapped bones.
- `feet`, `--lock-feet`, `--ground SCENE.json`: pins soles to scene treads (`--ground-object`, `--ground-align`), absorbs drops in knee/hip, and turns ground slides into lifted steps.
- `limbs` & `scale`: `limbs` fits three-bone chains; `people[N].scale` matches stature while the scene supplies uniform instance scale.
- `--fps N`, `--person N`, `--name NAME`: adds interpolated keys while keeping source instants; metrics report joint error, foot slide, ground miss, and jumps.

Drive a separate motion root with `people[N].root` (`[x,y,z,yaw]` rows, yaw in radians about `+Z`) and `"root"` in `--map`. Couple hands across two rigs with `rendom scene ik link NAME a=OBJ_A:hand_L b=OBJ_B:hand_R from=364f to=420f pull=0.75 --by anna` (`links` in `scene.json`; remove with `rendom scene ik unlink`). Jump frames flag source error changes faster than `2.4 m/s`. For rig-to-rig retargeting and live playback: `rendom guide meshes`. All flags: `rendom help retarget joints`.

## Picture

Run `rendom guide joints --picture` to write `joints.png` from the example above (fitted joint metrics and clip summary card).

## Usual mistake

- Naming a clip already present in the target `.glb` (`retarget.invalid`): pass an unused `--name` or omit it for `joints`.
