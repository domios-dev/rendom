# Edit a scene with Luau

Write several scene edits in one file, preview them, and keep or undo them as one revision.

## Example

Save the first block as `posts.txt` and the second as `lamps.luau` in an empty folder.

```text posts.txt
add post_01 class=free size_reason=post size=[0.2,0.2,2] at=[0,0,1]
add post_02 class=free size_reason=post size=[0.2,0.2,2] at=[2,0,1]
add post_03 class=free size_reason=post size=[0.2,0.2,2] at=[4,0,1]
add post_04 class=free size_reason=post size=[0.2,0.2,2] at=[6,0,1]
```

```text lamps.luau
-- Put a lamp on every third post.
for i, post in scene.find("post_*") do
  if i % 3 == 1 then
    scene.add("light.small", { name = post.name .. "_lamp", on = post.name, strength = 4 })
  end
end
```

```sh
rendom scene new --name lamp_posts --by anna
rendom scene apply posts.txt --by anna
rendom script check lamps.luau
rendom script run lamps.luau --by anna --dry-run
rendom script run lamps.luau --by anna
```

`scene.find("post_*")` visits matches in name order. Counting starts at 1, so the first and fourth posts get lamps.
Run `rendom scene undo --by anna` in the same folder to remove both lamps in one undo.

## Five values

- `scene.find(pattern)` reads named things. `scene.set("post_01.yaw", 30)` changes a field. `rand(key)` uses the scene seed and the given string.
- `space{at={1,2,0}, turn=30, mirror=true, lift=1}` makes a local space. Use `place:space{…}` to nest one, or pass `space=place` when adding a box or light.
- `ring(radius,count)`, `oval(rx,ry,count,offset)`, `row(count,dx)`, `grid(cols,rows,dx,dy)`, and `along(from,to,count)` give spaces in order. Offsets and turns are in degrees.
- `facing_middle(place,center)` turns a space toward the centre. `between(a,b)` gives the middle, turn and rail length. `on_top_of(thing)` gives a space on a named box.
- `script check` compares two fresh runs. The same build and platform give the same edits from the same scene and script. `--api` defaults to 1.

Use `--untrusted` to add a ten-second check for a script from someone else. Open the file and line in the error. `script.compile` means repair the syntax. For `script.run`, check arguments and types. Use the named choices for `script.unknown_name`. For `script.not_finite`, check zero denominators and invalid roots.

`script.too_long` means end the loop or split the edit. `script.too_large` means keep less data in the 256 MiB VM. For `script.too_much`, split the large call. If `script.not_same_twice` appears, check the order of the edits and how the script chooses seed keys.

## Picture

Run `rendom guide script --picture` to write the elevation of the four posts in the example.

## Usual mistake

- An edit script reads the current scene. Run the dry preview after changing the scene so you can see which things the script will edit.
