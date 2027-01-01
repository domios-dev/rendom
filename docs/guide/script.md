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

In a second empty folder, save this as `yard.luau`. The two yards use the same fence and house. The gate swings open, the house door faces the middle of the yard, and the second yard rises a metre.

```text yard.luau
local function yard(site, prefix)
  local function box(name, place, size)
    scene.add("box", {name=prefix..name, space=site:space(place), size=size, hangs="joined yard pieces"})
  end
  local posts = oval(7, 5, 12, 15)
  for i, post in posts do
    local id = string.format("%02d", i)
    box("post_"..id, facing_middle(post):lift(1), {.24,.24,2})
    local rail, length = between(post, posts[i % #posts + 1])
    if i == 1 then
      rail = rail:space{at={-.5*length+.18,0,0}}:turn(65):space{at={.5*length-.18,0,0}}
    end
    box(i == 1 and "gate" or "rail_"..id, rail:lift(1), {length-.36,.12,.17})
  end
  local house = facing_middle(space{at={0,2.5,0}})
  local function part(name, x, y, z, size) box(name, house:space{at={x,y,z}}, size) end
  part("back", 0,-1.1,1,{3.4,.15,2})
  for _, x in {-1,1} do
    local side = x < 0 and "_left" or "_right"
    part("side"..side, 1.625*x,0,1,{.15,2.05,2})
    part("front"..side, 1.1*x,1.1,1,{1.2,.15,2})
  end
  part("roof", 0,0,2.1,{3.7,2.6,.2})
  scene.add("light.small", {name=prefix.."lamp", space=site:space(house:space{at={0,1.38,1.85}})})
end
yard(space{}, "west_")
yard(space{at={17,0,0}, mirror=true, lift=1}, "east_")
```

```sh
rendom scene new --name two_yards --by anna
rendom script check yard.luau
rendom script run yard.luau --by anna
```

## Five values

- Read named things with `scene.find(pattern)`. Omitted fields read as their default or `nil`. Clear a field with `scene.set("post_01.yaw", nil)`.
- Nest a local space with `place:space{at={x,y,z}, turn=30, mirror=true, lift=1}` or pass any helper place to `place:space(other_place)`.
- Add a box or light with `space=place`. With `on="post_01"`, they inherit the support's position. A box in `on_top_of(thing)` rests on its base.
- `row(count,dx)` starts at the origin on +X. `grid(cols,rows,dx,dy)` advances across +X before starting the next row at +Y.
- `rand(key)` uses the scene seed and the given string, so the same key gives the same number.

Counts must be whole and at least zero. Counting starts at 1. `string.format("%02d", i)` gives names ending in 01, 02, and so on.

| Place | Position and axes looking down from +Z |
|---|---|
| `ring(r,n,offset)` | Zero starts on −Y. Angles increase counterclockwise in degrees, with local +X along the turn and +Y toward the middle. |
| `oval(rx,ry,n,offset)` | Same angles with separate X and Y radii. Use `facing_middle(place)` to aim +Y at the origin, or pass a centre as a second argument. |
| `along(from,to,n)` and `between(a,b)` | +X points along the line seen from above and +Y points left. `along` includes the endpoints (one place gives the start). `between` returns the midpoint space, true length and uphill angle in degrees. Use `roll=-slope` for a sloping box along +X. |
| Mirror, turn and lift | A space reflects local X before turning, so child yaw `a` becomes `turn-a`. With no mirror it becomes `turn+a`. Lift adds to Z, including lights. |

`script check` and `script run` both compare edits from two fresh VMs on the same build and platform. This catches many order and identity mistakes, though matching twice cannot prove repeatability. If you see `script.not_same_twice`, inspect the first differing edit and use names as table keys. `--api` defaults to 1.

Use the file and line in the error. `script.compile` means repair syntax. For `script.run`, check types and declare variables and functions with `local`. Follow the choices in `script.unknown_name`. For `script.not_finite`, check denominators and roots.

`script.too_long` means end the loop or split the edit. `script.too_large` means keep less data in the 256 MiB VM. `script.too_much` means split large calls or reduce the edits held together, which have a 64 MiB limit. `--untrusted` adds a ten-second check.

This Luau environment leaves out `tostring`, `print`, `table.sort`, `table.concat`, `string.find`, `next` and `pcall`. Start with `scene.find` for name order or build an array in the order you want. Join short text with `..`, format numbers with `string.format` and use `thing.name` for names. Check optional fields against `nil`.

## Picture

Run `rendom guide script --picture` to write the lamp elevation and a plan of the two yards.

## Usual mistake

- An edit script reads the current scene. Run the dry preview after changing the scene so you can see which things the script will edit.
