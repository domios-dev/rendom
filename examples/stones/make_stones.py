"""A piece of a round wall with a pointed window, corbels above it and rows of slates: every stone of the mason close up.

    py examples/stones/make_stones.py            writes side, behind, far and nearer.scene.json and time.json beside this file
    py examples/stones/make_stones.py --boxes    and two of them with boxes in the same places
    rendom table make --scene examples/stones/side.scene.json      makes the stones of the window (once for each scene)

All sizes in metres. The middle of the wall is at zero, the window looks to -Y.
"""
import itertools, json, math, random, sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).parent
OUT, THICK, COURSE, LONG, JOINT = 5.2, 0.5, 0.36, 0.74, 0.009       # wall: outer radius, depth, row, stone, gap
WINDOW = dict(w=1.5, h=2.7, d=0.62, z=1.44, jamb=0.24, point=1.0)    # z: its foot
STEP, SPLAY, SILL = 0.36, 0.45, 0.2      # of its stones: how high, how far they open to the front, the lowest
SEEN = math.radians(62)                                             # only this much of the round is built
WALL_TOP, SLOPE = 5.04, math.radians(58)
dice = random.Random(7)


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def turn(yaw, lean=0.0):
    """First `lean` round X, then `yaw` round Z."""
    s, c, ls, lc = math.sin(yaw / 2), math.cos(yaw / 2), math.sin(lean / 2), math.cos(lean / 2)
    return [c * ls, s * ls, s * lc, c * lc]


class Stones:
    def __init__(self):
        self.rows, self.shapes = [], []

    def shape(self, **stone):
        if stone not in self.shapes:
            self.shapes.append(stone)
        return self.shapes.index(stone) + 1

    def add(self, place, size, turned, shape=0):
        self.rows.append((place, size, turned, shape))

    def build(self, origin):
        # half the box around a turned stone: the columns of its turn, each with half its size
        def reach(row, i):
            x, y, z, w = row[2]
            m = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                 [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                 [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
            return sum(abs(m[i][k]) * row[1][k] / 2 for k in range(3))

        low = [min(r[0][i] - reach(r, i) for r in self.rows) for i in range(3)]
        high = [max(r[0][i] + reach(r, i) for r in self.rows) for i in range(3)]
        at = [(a + b) / 2 for a, b in zip(low, high)]
        size = [round(b - a, 4) for a, b in zip(low, high)]
        near = lambda v, n=5: [round(x, n) for x in v]
        table = {
            "id": {"u32": [i + 1 for i in range(len(self.rows))]},
            "seed": {"u32": [random.Random(origin * 100003 + i).getrandbits(31) for i in range(len(self.rows))]},
            "rest_place": {"vec3": [near([p - a for p, a in zip(r[0], at)]) for r in self.rows]},
            "full_size": {"vec3": [near(r[1]) for r in self.rows]},
            "rest_turn": {"turn": [near(r[2], 7) for r in self.rows]},
            "shape": {"u32": [r[3] for r in self.rows]},
        }
        return dict(size=size, at=near(at), build={"kind": "pieces", "table": table, "shapes": self.shapes})


def around(angle, radius, z):
    """Angle 0 is the front, -Y; it grows to the right."""
    return [radius * math.sin(angle), -radius * math.cos(angle), z]


def arch_half(z):
    """Half the width of the window frame at a height, and how much its outline leans there."""
    w, h, jamb = WINDOW["w"], WINDOW["h"], WINDOW["jamb"]
    half = w / 2 - jamb
    radius = 2 * half * WINDOW["point"]
    out = radius + jamb
    spring = WINDOW["z"] + h - math.sqrt(out ** 2 - (radius - half) ** 2)
    if z <= spring:
        return w / 2, 0.0
    up = min((z - spring) / out, 1.0)
    return half - radius + out * math.sqrt(1 - up * up), math.asin(up)


def cut_stone(wall, left, right, low, high, lean_left, lean_right, radius, thick):
    """A stone from one angle to another. Its ends may lean, to fit round the arch: then the faces are written out."""
    middle, half = (left + right) / 2, (right - left) / 2
    wide, back = 2 * radius * math.sin(half), (radius - thick) / radius
    size = [wide - JOINT, thick, high - low - JOINT]
    place = around(middle, radius * math.cos(half) - thick / 2, (low + high) / 2)
    if not lean_left and not lean_right:
        wall.add(place, size, turn(middle), wall.shape(stone="ring", narrow=round(back, 3)))
        return
    w, h = size[0] / 2, size[2] / 2
    faces = [[0, -1, 0, thick / 2], [0, 1, 0, thick / 2], [0, 0, -1, h], [0, 0, 1, h]]
    slant = w * (1 - back) / thick
    for side, lean in ((-1, lean_left), (1, lean_right)):
        # the leaning end is a tangent to the arch: above, the stone reaches farther than below
        n = [side * math.cos(lean), slant, -math.sin(lean)]
        d = w * math.cos(lean) - slant * thick / 2
        faces.append([round(x, 5) for x in (*n, d)])
    # its box is a little wider than the stone in the middle; the piece gets the true one
    def reach(side, lean):
        d = faces[4 if side < 0 else 5][3]
        return max((d - slant * y + math.sin(lean) * z) / math.cos(lean) for y in (-thick / 2, thick / 2) for z in (-h, h))
    l, r = reach(-1, lean_left), reach(1, lean_right)
    shift = (r - l) / 2
    place = [place[0] + shift * math.cos(middle), place[1] + shift * math.sin(middle), place[2]]
    wall.add(place, [l + r, thick, size[2]], turn(middle), wall.shape(name="beside_the_arch", faces=faces))


def make_wall():
    wall = Stones()
    rows = round(WALL_TOP / COURSE)
    for row in range(rows):
        low, high = row * COURSE, (row + 1) * COURSE
        step = LONG / OUT
        edges, at = [], -SEEN + (step / 2 if row % 2 else 0) * 1.0
        while at < SEEN:
            edges.append(at)
            at += step * (1 + 0.22 * dice.uniform(-1, 1))
        inside = WINDOW["z"] - 1e-6 < (low + high) / 2 < WINDOW["z"] + WINDOW["h"]
        half, lean = arch_half((low + high) / 2) if inside else (0, 0)
        hole = math.asin((half + JOINT / 2) / OUT) if inside else 0
        for left, right in zip(edges, edges[1:]):
            if not inside:
                cut_stone(wall, left, right, low, high, 0, 0, OUT, THICK)
                continue
            # what the window leaves of this stone, to its left and to its right; scraps go to the neighbour
            if left < -hole:
                end = min(right, -hole)
                if right > -hole - 0.35 * step:
                    end = -hole
                if left < -hole - 0.35 * step:
                    cut_stone(wall, left, end, low, high, 0, lean if end == -hole else 0, OUT, THICK)
            if right > hole:
                begin = max(left, hole)
                if left < hole + 0.35 * step:
                    begin = hole
                if right > hole + 0.35 * step:
                    cut_stone(wall, begin, right, low, high, lean if begin == hole else 0, 0, OUT, THICK)
    return wall


def make_corbels():
    corbels = Stones()
    kinds = [corbels.shape(stone="corbel", lip=lip, round=r, foot=0.24) for lip, r in ((0.26, 1.0), (0.3, 0.85), (0.24, 0.95))]
    count = round(2 * SEEN * OUT / 0.62)
    deep = 0.78
    for i in range(count):
        angle = -SEEN + (i + 0.5) * 2 * SEEN / count
        place = around(angle, OUT + 0.5 - deep / 2, WALL_TOP + 0.29)
        corbels.add(place, [0.33 + 0.02 * dice.uniform(-1, 1), deep, 0.56], turn(angle), kinds[dice.randrange(3)])
        # the wall goes on between them
        at = angle + SEEN / count
        cut_stone(corbels, at - 0.031, at + 0.031, WALL_TOP, WALL_TOP + 0.57, 0, 0, OUT, 0.4)
    # two rings that they carry, the upper one farther out, and a low one under the roof
    for low, high, radius, thick, long in ((0.57, 0.83, OUT + 0.55, 0.9, 0.85), (0.83, 1.0, OUT + 0.64, 1.0, 1.0),
                                           (1.0, 1.4, OUT + 0.5, 0.8, 0.8)):
        number = round(2 * SEEN * radius / long)
        for i in range(number + 1):
            left = -SEEN + (i - 0.5 * (high > 0.9)) * 2 * SEEN / number
            cut_stone(corbels, left, left + 2 * SEEN / number, WALL_TOP + low, WALL_TOP + high, 0, 0, radius, thick)
    return corbels


def make_slates():
    slates = Stones()
    kinds = [slates.shape(stone="slate", slant=s, corners=c, thin=0.45)
             for s, c in ((0.05, 0.0), (-0.06, 0.03), (0.02, 0.08), (-0.03, 0.0), (0.09, 0.05))]
    long, shown, thick = 0.62, 0.27, 0.034
    foot, radius = WALL_TOP + 0.97, OUT + 0.78
    for row in range(11):
        up = row * shown
        r = radius - up * math.cos(SLOPE)
        count = round(2 * SEEN * r / 0.34)
        for i in range(count + 1):
            angle = -SEEN + (i - 0.5 * (row % 2)) * 2 * SEEN / count
            own = 0.012 * dice.uniform(-1, 1)
            # lies on two others: a little flatter than the roof
            tilt = SLOPE - 0.045 + 0.012 * dice.uniform(-1, 1)
            mid = long / 2 + own
            z = foot + up * math.sin(SLOPE) + mid * math.sin(tilt)
            place = around(angle, r - mid * math.cos(tilt) + thick * math.sin(tilt), z + thick * math.cos(tilt))
            size = [2 * SEEN * r / count - 0.006 - 0.012 * dice.random(), thick * dice.uniform(0.85, 1.2), long]
            slates.add(place, size, turn(angle + 0.012 * dice.uniform(-1, 1), -(math.pi / 2 - tilt)), kinds[dice.randrange(5)])
    return slates


def make_mortar():
    """A layer in each joint of the window, 18 mm behind the faces of its stones: their bevels end there, and no chip
    beside a joint shows it. Without it one looks through the open joints at the lit pane. The joints lie where the
    table `window_frame` puts them."""
    w, h, d, jamb = WINDOW["w"], WINDOW["h"], WINDOW["d"], WINDOW["jamb"]
    back, thin, half, splay = 0.018, 0.006, w / 2 - jamb, SPLAY * jamb
    radius = 2 * half * WINDOW["point"]
    foot = WINDOW["z"]
    spring = foot + h - math.sqrt((radius + jamb) ** 2 - (radius - half) ** 2)
    mortar = Stones()

    def layer(normal, distance, bounds):
        """The thin plate on one plane, between bounds; both as direction and distance."""
        planes = [(normal, distance + thin), ([-x for x in normal], thin - distance)] + bounds
        planes += [([0, -1, 0], d / 2 - back), ([0, 1, 0], d / 2 - back)]
        corners = []
        for a, b, c in itertools.combinations(planes, 3):
            bc, ca, ab = cross(b[0], c[0]), cross(c[0], a[0]), cross(a[0], b[0])
            det = sum(x * y for x, y in zip(a[0], bc))
            if abs(det) < 1e-9:
                continue
            p = [(a[1] * bc[k] + b[1] * ca[k] + c[1] * ab[k]) / det for k in range(3)]
            if all(sum(x * y for x, y in zip(n, p)) < e + 1e-7 for n, e in planes):
                corners.append(p)
        low, high = [min(p[k] for p in corners) for k in range(3)], [max(p[k] for p in corners) for k in range(3)]
        middle = [(a + b) / 2 for a, b in zip(low, high)]
        faces = [[*(round(x, 6) for x in n), round(e - sum(x * y for x, y in zip(n, middle)), 6)] for n, e in planes]
        mortar.add([middle[0], middle[1] - OUT + 0.18, middle[2]], [b - a for a, b in zip(low, high)], turn(0),
                   mortar.shape(name="mortar", faces=faces))

    rows = max(round((spring - foot - SILL) / STEP), 1)
    arc = math.acos((radius - half) / (radius + jamb))
    count = max(round(arc * (radius + jamb / 2) / STEP), 2)
    for side in (-1, 1):
        sides = [([side, 0, 0], w / 2 - back), ([-side, -splay / d, 0], -half - back - splay / 2)]
        for row in range(rows + 1):
            z = foot + SILL + row * (spring - foot - SILL) / rows
            falls = splay if row == 0 else 0        # the sill falls towards the front
            layer([0, -falls / d, 1], z - falls / 2, sides)
        cx = side * (half - radius)
        for i in range(1, count):
            c, s = math.cos(i * arc / count), math.sin(i * arc / count)
            here = side * c * cx + s * spring
            layer([-side * s, 0, c], -side * s * cx + c * spring, [
                ([side * c, 0, s], here + radius + jamb - back),
                ([-side * c, -splay / d, -s], -here - radius - back - splay / 2), ([-side, 0, 0], 0)])
    # the two halves of the arch meet in the middle
    tip = lambda r: spring + math.sqrt(r ** 2 - (radius - half) ** 2)
    layer([1, 0, 0], 0, [([0, 0, 1], tip(radius + jamb) - 2 * back), ([0, -splay / d, -1], -tip(radius) - 2 * back - splay / 2)])
    return mortar.build(4)


def scene(name, light, camera):
    dice.seed(7)
    things = [("wall", make_wall(), 1), ("corbels", make_corbels(), 2), ("slates", make_slates(), 3)]
    reason = {"class": "block", "size_reason": "a piece of a tower, built to look at its stones"}
    held = {"wall": {}, "corbels": {"hangs": "their backs lie in the wall"}, "slates": {"hangs": "on the attic"}}
    objects = [dict(name=n, look="stone" if n != "slates" else "roof", **reason, **held[n], **s.build(o)) for n, s, o in things]
    w = WINDOW
    objects.append({"name": "window", "look": "stone", "hangs": "in the wall", **reason, "size": [w["w"], w["d"], w["h"]],
                    "at": [0, round(-OUT + 0.18, 4), round(w["z"] + w["h"] / 2, 4)],
                    "build": {"kind": "pieces", "table": {"made_by": {"builtin": "window_frame", "with": {
                        "jamb": w["jamb"], "point": w["point"], "course": STEP, "splay": SPLAY, "sill": SILL, "joint": 0.005}}}}})
    objects.append({"name": "mortar", "look": "mortar", "hangs": "in the joints", **reason, **make_mortar()})
    objects.append({"name": "pane", "look": "pane", "hangs": "in the frame", **reason, "size": [1.03, 0.04, 2.3], "at": [0, -OUT + 0.44, 2.72]})
    objects.append({"name": "inside", "look": "dark", **reason, "size": [5.4, 2.6, 6.0], "at": [0, -2.2, 3.0]})
    objects.append({"name": "attic", "look": "dark", **reason, "size": [4.4, 1.6, 2.6], "at": [0, -2.6, 7.3]})
    objects.append({"name": "ground", "look": "ground", "class": "stage", "size": [60, 60, 0.2], "at": [0, 0, -0.1], "build": {"kind": "plane"}})
    # the pieces of one building stand in each other's boxes
    names = [o["name"] for o in objects if o["name"] != "ground"]
    for o in objects[:-1]:
        o["into"] = [n for n in names if n != o["name"]]
    return {
        "schema": "rendom.scene/1", "name": "stones_" + name, "frame": [1080, 1920], "seed": 7, "objects": objects,
        "looks": {
            # edges as a worn wall has them: a good centimetre and a half, more than a pixel from here
            "stone": {"kind": "material.slate", "values": {"bevel": 0.017, "chip_depth": 0.036, "chip_share": 0.3}},
            "roof": {"kind": "material.slate", "values": {"bevel": 0.007, "chip_depth": 0.03, "chip_share": 0.4}},
            "mortar": {"kind": "material.plain", "values": {"colour": [0.035, 0.04, 0.05], "roughness": 0.95}},
            "dark": {"kind": "material.plain", "values": {"colour": [0.006, 0.007, 0.009], "roughness": 0.9}},
            "ground": {"kind": "material.plain", "values": {"colour": [0.03, 0.035, 0.045], "roughness": 0.7}},
            "pane": {"kind": "material.pane", "values": {"glow": 2.2, "dark_share": 0, "warmth": 2600}},
            **light,
        },
        "shots": [{"name": "main", "from": 0, "to": camera[-1]["at"], "shutter": 0.5, "camera": camera}],
    }


SIDE = {
    "key": {"kind": "light.key", "values": {"direction": [-0.9, -0.42, 0.5], "colour": [0.75, 0.86, 1.0], "strength": 3.2, "size": 1.5}},
    "sky": {"kind": "light.sky", "values": {"fill": [0.03, 0.045, 0.08]}},
}
BEHIND = {
    "key": {"kind": "light.key", "values": {"direction": [-0.93, 0.2, 0.42], "colour": [0.75, 0.86, 1.0], "strength": 7, "size": 1.5}},
    "rim": {"kind": "light.rim", "values": {"direction": [0.8, 0.35, 0.5], "colour": [0.5, 0.7, 1.0], "strength": 2}},
    "sky": {"kind": "light.sky", "values": {"fill": [0.03, 0.045, 0.08], "glow": [0.03, 0.05, 0.09]}},
}
CAMERA = [{"at": 0, "pos": [-3.4, -11.6, 2.6], "target": [-0.35, -5.0, 4.2], "vfov": 46},
          {"at": 1, "pos": [-3.0, -11.75, 2.7], "target": [-0.3, -5.0, 4.2], "vfov": 46}]

# the same wall from 42 m: a stone is then about 30 pixels wide, and its edges are thinner than one
FAR = [{"at": 0, "pos": [-14.0, -44.0, 3.0], "target": [-0.35, -5.0, 4.6], "vfov": 20},
       {"at": 1, "pos": [-12.8, -44.4, 3.2], "target": [-0.3, -5.0, 4.6], "vfov": 20}]

# from 70 m to 14 m, by the same share of the way in every frame: facets of slate grow from half a pixel to three
NEARER = [{"at": round(4 * i / 8, 3), "ease": "spline", "pos": [round(x, 3) for x in
           (-0.33 * d, -5.0 - 0.94 * d, 3.6 - 0.02 * d)], "target": [-0.5, -5.0, round(4.4 - 0.2 * i / 8, 3)], "vfov": 20}
          for i, d in ((i, 70 * (14 / 70) ** (i / 8)) for i in range(9))]


def as_boxes(scene):
    """The same places and sizes without shapes, to compare time and memory. The window is left out: it has only shapes."""
    scene["objects"] = [thing for thing in scene["objects"] if thing["name"] not in ("window", "mortar")]
    for thing in scene["objects"]:
        thing["into"] = [n for n in thing.get("into", []) if n not in ("window", "mortar")]
    for thing in scene["objects"]:
        build = thing.get("build", {})
        build.pop("shapes", None)
        build.get("table", {}).pop("shape", None)
    return scene


if __name__ == "__main__":
    for name, light, camera in (("side", SIDE, CAMERA), ("behind", BEHIND, CAMERA), ("far", SIDE, FAR), ("nearer", SIDE, NEARER)):
        (HERE / f"{name}.scene.json").write_text(json.dumps(scene(name, light, camera)) + "\n", encoding="utf-8", newline="\n")
    if "--boxes" in sys.argv:
        for name, camera in (("side", CAMERA), ("far", FAR)):
            text = json.dumps(as_boxes(scene(name + "_boxes", SIDE, camera))) + "\n"
            (HERE / f"{name}_boxes.scene.json").write_text(text, encoding="utf-8", newline="\n")
    (HERE / "time.json").write_text(json.dumps({"rate": [24, 1], "end": 192000, "strikes": {}}) + "\n", encoding="utf-8", newline="\n")
