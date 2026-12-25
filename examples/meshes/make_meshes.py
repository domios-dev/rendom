"""Meshes of triangles in the engine: a dead tree, a bush of leaves cut out of cards, a hut with poles and wires, three
broken stones and an urn of 170,000 triangles are written as .glb files, and a scene that draws them, the tree and the stones as copies.

    py examples/meshes/make_meshes.py [STONES]      writes meshes/*.glb, meshes.scene.json and time.json beside this file
    rendom frame --scene examples/meshes/meshes.scene.json --at 0f --quality look

Everything is made of numbers here; nothing was taken from anywhere.
"""
import hashlib, json, math, pathlib, random, struct, sys, zlib
from array import array

HERE = pathlib.Path(__file__).parent
near = lambda v, n=4: [round(x, n) for x in v]
add = lambda a, b: [x + y for x, y in zip(a, b)]
sub = lambda a, b: [x - y for x, y in zip(a, b)]
mul = lambda a, k: [x * k for x in a]
dot = lambda a, b: sum(x * y for x, y in zip(a, b))
cross = lambda a, b: [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(v):
    long = math.sqrt(dot(v, v))
    return mul(v, 1 / long) if long > 1e-12 else [0, 0, 1]


class Skin:
    """Triangles of one part. Z is up here as in the engine; the file turns it."""

    def __init__(self, name, material):
        self.name, self.material = name, material
        self.places, self.normals, self.uv, self.list = [], [], [], []

    def corner(self, place, normal, uv=(0, 0)):
        self.places.append(place)
        self.normals.append(normal)
        self.uv.append(uv)
        return len(self.places) - 1

    def flat(self, *places, uv=None):
        """A flat face with three or more corners, seen where they run against the clock."""
        normal = unit(cross(sub(places[1], places[0]), sub(places[2], places[0])))
        own = [self.corner(p, normal, uv[n] if uv else (dot(p, [1, 1, 0]), -p[2])) for n, p in enumerate(places)]
        for i in range(1, len(own) - 1):
            self.list += [own[0], own[i], own[i + 1]]

    def box(self, middle, size, turn=0.0):
        c, s = math.cos(turn), math.sin(turn)
        at = lambda x, y, z: add(middle, [c * x * size[0] / 2 - s * y * size[1] / 2, s * x * size[0] / 2 + c * y * size[1] / 2, z * size[2] / 2])
        for a, b, d, e in [((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)), ((1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)),
                           ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)), ((-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)),
                           ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)), ((-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1))]:
            self.flat(at(*a), at(*b), at(*d), at(*e))

    def tube(self, way, radii, sides):
        """A round skin along a line of places."""
        first, side = None, None
        for i, (place, r) in enumerate(zip(way, radii)):
            along = unit(sub(way[min(i + 1, len(way) - 1)], way[max(i - 1, 0)]))
            side = side or ([1, 0, 0] if abs(along[0]) < 0.8 else [0, 1, 0])
            side = unit(sub(side, mul(along, dot(side, along))))     # carried on, so that it does not twist
            other = cross(along, side)
            ring = []
            for k in range(sides + 1):
                a = 2 * math.pi * k / sides
                out = add(mul(side, math.cos(a)), mul(other, math.sin(a)))
                ring.append(self.corner(add(place, mul(out, r)), out, (k / sides, i / 3)))
            if first:
                for k in range(sides):
                    a, b, c, d = first[k], first[k + 1], ring[k + 1], ring[k]
                    self.list += [a, b, c, a, c, d]
            first = ring

    def sheet(self, across, down, at):
        """A skin over a grid: `at` gives the place for two shares, the normals come from its neighbours."""
        grid = [[at(u / across, v / down) for u in range(across + 1)] for v in range(down + 1)]
        start = len(self.places)
        for v in range(down + 1):
            for u in range(across + 1):
                # it closes round the sides, so its first and last column are neighbours
                left, right = grid[v][u - 1 if u else across - 1], grid[v][u + 1 if u < across else 1]
                low, high = grid[max(v - 1, 0)][u], grid[min(v + 1, down)][u]
                self.corner(grid[v][u], unit(cross(sub(right, left), sub(high, low))), (u / across, v / down))
        for v in range(down):
            for u in range(across):
                a = start + v * (across + 1) + u
                b, c, d = a + 1, a + across + 1, a + across + 2
                self.list += [a, b, d, a, d, c]


def picture(size, dot):
    """A PNG from a function that gives red, green and blue, 0 to 255, for each dot, and with a fourth number how much is there."""
    kind = 2 if len(dot(0, 0)) == 3 else 6
    rows = b"".join(b"\0" + bytes(int(max(0, min(255, c))) for x in range(size) for c in dot(x / size, y / size)) for y in range(size))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, kind, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")


def waves(seed, stretch):
    """Rough stripes that run on over all four sides."""
    dice = random.Random(seed)
    all = [(dice.randint(3, 26), dice.randint(-3, 3), dice.uniform(0, 6.28), dice.uniform(0.3, 1)) for _ in range(14)]
    return lambda u, v: sum(k * math.sin(2 * math.pi * (a * u + b * stretch * v) + p) for a, b, p, k in all) / 7


def write(name, skins, materials, pictures={}):
    """One .glb. Y is up in the file, and its front looks to +Z."""
    data, views, accessors, nodes, meshes = bytearray(), [], [], [], []

    def numbers(kind, values, size, shape, target, edges=False):
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(values) * values.itemsize, "target": target})
        data.extend(values.tobytes())
        own = {"bufferView": len(views) - 1, "componentType": kind, "count": len(values) // size, "type": shape}
        if edges:
            own |= {"min": [min(values[i::size]) for i in range(size)], "max": [max(values[i::size]) for i in range(size)]}
        accessors.append(own)
        return len(accessors) - 1

    turned = lambda all: array("f", (x for p in all for x in (p[0], p[2], -p[1])))
    names = list(materials)
    for skin in skins:
        primitive = {"attributes": {"POSITION": numbers(5126, turned(skin.places), 3, "VEC3", 34962, True),
                                    "NORMAL": numbers(5126, turned(skin.normals), 3, "VEC3", 34962),
                                    "TEXCOORD_0": numbers(5126, array("f", (x for p in skin.uv for x in p)), 2, "VEC2", 34962)},
                     "indices": numbers(5125, array("I", skin.list), 1, "SCALAR", 34963), "material": names.index(skin.material)}
        meshes.append({"name": skin.name, "primitives": [primitive]})
        nodes.append({"name": skin.name, "mesh": len(meshes) - 1})
    own = [{"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*colour, 1], "roughnessFactor": rough, "metallicFactor": 0}}
           for name, (colour, rough) in materials.items()]
    images = []
    for n, (material, png) in enumerate(pictures.items()):
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(png)})
        data.extend(png + b"\0" * (-len(png) % 4))
        images.append({"bufferView": len(views) - 1, "mimeType": "image/png", "name": material})
        own[names.index(material)]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": n}
        if png[25] == 6:                                             # it has clear places
            own[names.index(material)] |= {"alphaMode": "MASK", "doubleSided": True}
    text = {"asset": {"version": "2.0", "generator": "RENDOM examples/meshes"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
            "nodes": nodes, "meshes": meshes, "materials": own, "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(data)}]}
    if images:
        text |= {"images": images, "textures": [{"source": n} for n in range(len(images))]}
    text = json.dumps(text, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    file = struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data)) + struct.pack("<I4s", len(text), b"JSON") + text
    file += struct.pack("<I4s", len(data), b"BIN\0") + bytes(data)
    folder = HERE / "meshes"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.glb").write_bytes(file)
    places = [p for skin in skins for p in skin.places]
    size = [max(p[i] for p in places) - min(p[i] for p in places) for i in range(3)]
    middle = [(max(p[i] for p in places) + min(p[i] for p in places)) / 2 for i in range(3)]
    print(f"{name}.glb: {sum(len(s.list) for s in skins) // 3} triangles, {len(file)} bytes")
    return {"file": f"meshes/{name}.glb", "digest": hashlib.sha256(file).hexdigest(), "size": near(size), "middle": near(middle)}


def tree(seed=3):
    """Dead wood: every branch bends, thins out and parts, down to twigs of a few millimetres."""
    dice, wood = random.Random(seed), Skin("wood", "bark")

    def branch(place, way, long, thick, depth):
        steps = max(3, 7 - depth)
        line, radii = [place], [thick]
        for i in range(steps):
            bend = [dice.gauss(0, 0.13 + 0.05 * depth) for _ in range(3)]
            way = unit(add(add(way, bend), [0, 0, 0.05 * depth]))
            place = add(place, mul(way, long / steps))
            line.append(place)
            radii.append(thick * (1 - 0.55 * (i + 1) / steps))
        if depth == 0:
            radii[0] *= 1.7                                          # where the roots begin
        wood.tube(line, radii, max(3, 11 - 2 * depth))
        if depth == 5:
            return
        for _ in range(dice.choice([2, 3, 3]) + (depth == 0) * 2):
            i = dice.randint(steps // 2, steps)
            out = unit([dice.gauss(0, 1), dice.gauss(0, 1), dice.uniform(-0.2, 0.8)])
            branch(line[i], unit(add(mul(way, 0.8), mul(out, 0.9))), long * dice.uniform(0.55, 0.8), radii[i] * dice.uniform(0.55, 0.8), depth + 1)

    branch([0, 0, 0], [0.06, 0, 1], 3.4, 0.24, 0)
    ridges = waves(1, 1)
    bark = picture(128, lambda u, v: [150 + 95 * ridges(u, v), 135 + 85 * ridges(u, v), 120 + 75 * ridges(u, v)])
    return write("dead_tree", [wood], {"bark": ([0.22, 0.17, 0.13], 0.9)}, {"bark": bark})


def hut():
    wall, roof, wood, wire, dark = Skin("house", "plaster"), Skin("roof", "tiles"), Skin("poles", "wood"), Skin("wires", "wire"), Skin("holes", "dark")
    x, y, h, top = 2.4, 1.9, 2.7, 4.6
    for a, b in [((-x, -y), (x, -y)), ((x, -y), (x, y)), ((x, y), (-x, y)), ((-x, y), (-x, -y))]:
        wall.flat([*a, 0], [*b, 0], [*b, h], [*a, h])
    wall.flat([x, -y, h], [x, y, h], [x, 0, top - 0.1])
    wall.flat([-x, y, h], [-x, -y, h], [-x, 0, top - 0.1])
    for side in (-1, 1):                                             # rows of tiles, each a little over the next
        for row in range(9):
            a, b = row / 9, (row + 1.15) / 9
            at = lambda t, up: [side * (y + 0.35) * (1 - t), h - 0.3 + (top - h + 0.3) * t + up]
            (ya, za), (yb, zb) = at(a, 0.07), at(min(b, 1), 0.02)
            for n in range(16):
                l, r = -x - 0.3 + n * 0.3375, -x - 0.3 + (n + 0.96) * 0.3375
                quad = [[l, ya, za], [r, ya, za], [r, yb, zb], [l, yb, zb]]
                foot = [[l, ya, za - 0.05], [r, ya, za - 0.05], [r, ya, za], [l, ya, za]]
                for q in (quad, foot):
                    roof.flat(*(q if side < 0 else q[::-1]))
    dark.box([0.9, -y, 1.0], [0.85, 0.06, 2.0])
    dark.box([-0.9, -y, 1.55], [0.9, 0.06, 0.9])
    for at in ([0.44, 1.0], [1.36, 1.0]):
        wood.box([at[0], -y - 0.03, at[1]], [0.09, 0.12, 2.1])
    for z in (1.08, 2.02):
        wood.box([-0.9, -y - 0.03, z], [1.08, 0.12, 0.08])
    stains = waves(4, 3)

    def plaster(u, v):                                               # boards of a metre, stained by rain
        edge = min(abs(4 * u % 1), 1 - abs(4 * u % 1)) < 0.03
        tone = 215 + 30 * stains(u, v) - 110 * edge
        return [tone, 0.96 * tone, 0.88 * tone]

    poles = [[-5.2, -1.2, 0], [4.4, 1.6, 0], [10.5, 4.5, 0]]
    for p in poles:
        wood.tube([p, add(p, [0.03, 0, 3]), add(p, [0, 0.04, 6.4])], [0.11, 0.095, 0.075], 9)
        wood.box(add(p, [0, 0, 5.9]), [0.09, 1.5, 0.11], 0.3)
    for a, b in zip(poles, poles[1:]):                               # wires of a few millimetres hang between them
        for off in (-0.65, 0, 0.65):
            ends = [add(p, [-math.sin(0.3) * off, math.cos(0.3) * off, 6.0]) for p in (a, b)]
            line = [add(add(mul(ends[0], 1 - t), mul(ends[1], t)), [0, 0, -2.2 * t * (1 - t)]) for t in (i / 24 for i in range(25))]
            wire.tube(line, [0.006] * 25, 5)
    return write("hut", [wall, roof, wood, wire, dark], {
        "plaster": ([0.42, 0.37, 0.30], 0.9), "tiles": ([0.20, 0.07, 0.045], 0.8), "wood": ([0.11, 0.08, 0.055], 0.85),
        "wire": ([0.02, 0.02, 0.022], 0.5), "dark": ([0.012, 0.012, 0.014], 0.6)}, {"plaster": picture(256, plaster)})


def bush(cards=520):
    """Each card is two triangles with a twig of eleven leaves on it; what is between them is cut out by the picture."""
    dice, green = random.Random(21), Skin("leaves", "leaf")

    def twig(u, v):
        x, y, there, tone = u - 0.5, 1 - v, abs(u - 0.5) < 0.008 and v > 0.12, 60
        for n in range(11):
            side, foot = (-1) ** n * (n < 10), 0.08 + 0.075 * n
            dx, dy = x, y - foot
            a = side * 1.05
            along, across = dx * math.sin(a) + dy * math.cos(a), dx * math.cos(a) - dy * math.sin(a)
            long = 0.34 - 0.017 * n
            if 0 < along < long and abs(across) < 0.085 * math.sin(math.pi * (along / long) ** 0.8):
                there, tone = True, 150 + 60 * (n % 3) / 2 - 45 * (abs(across) < 0.006)
        return [0.62 * tone, tone, 0.30 * tone, 255 if there else 0]

    for _ in range(cards):
        out = unit([dice.gauss(0, 1), dice.gauss(0, 1), dice.uniform(-0.3, 1.2)])
        middle = add(mul(out, dice.uniform(0.35, 0.95)), [0, 0, 0.75])
        up = unit(add(mul(out, 0.7), [dice.gauss(0, 0.4), dice.gauss(0, 0.4), 0.6]))
        side = unit(cross(up, [dice.gauss(0, 1), dice.gauss(0, 1), dice.gauss(0, 1)]))
        s = dice.uniform(0.22, 0.38)
        green.flat(*(add(middle, add(mul(side, a * s), mul(up, b * s))) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))),
                   uv=[(0, 1), (1, 1), (1, 0), (0, 0)])
    return write("bush", [green], {"leaf": ([0.42, 0.42, 0.42], 0.7)}, {"leaf": picture(128, twig)})


def stone(seed):
    """A lump cut by a dozen planes: flat faces with sharp edges between them, some of them hewn once more."""
    dice, skin = random.Random(100 + seed), Skin("stone", "stone")
    planes = [(unit([dice.gauss(0, 1) for _ in range(3)]), dice.uniform(0.32, 0.55)) for _ in range(16)]
    planes += [([0, 0, -1], 0.33), ([0, 0, 1], 0.42), ([1, 0, 0], 0.6), ([-1, 0, 0], 0.6), ([0, 1, 0], 0.5), ([0, -1, 0], 0.5)]
    for i, (n, d) in enumerate(planes):
        a = unit(cross(n, [0, 0, 1] if abs(n[2]) < 0.9 else [1, 0, 0]))
        b = cross(n, a)
        face = [add(mul(n, d), add(mul(a, 3 * u), mul(b, 3 * v))) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for j, (m, e) in enumerate(planes):                          # what the other planes leave of it
            if i != j:
                cut = []
                for p, q in zip(face, face[1:] + face[:1]):
                    s, t = dot(p, m) - e, dot(q, m) - e
                    cut += [p] if s <= 0 else []
                    cut += [add(p, mul(sub(q, p), s / (s - t)))] if s * t < 0 else []
                face = cut
        if len(face) > 2:
            skin.flat(*face)
    return write(f"stone_{seed}", [skin], {"stone": ([0.22, 0.20, 0.18], 0.9)})


def urn(across=480, down=180):
    """Turned, fluted and knotted: smooth all over, with edges that catch light."""
    line = [(0, 0), (0.30, 0), (0.33, 0.03), (0.30, 0.07), (0.17, 0.12), (0.12, 0.2), (0.17, 0.27), (0.36, 0.42), (0.47, 0.64), (0.47, 0.86),
            (0.36, 1.05), (0.25, 1.14), (0.23, 1.21), (0.34, 1.29), (0.38, 1.33), (0.36, 1.36), (0.22, 1.33), (0.17, 1.2), (0.0, 1.15)]

    def at(u, v):
        x = v * (len(line) - 1)
        i, t = min(int(x), len(line) - 2), 0
        t = x - i
        p = [line[max(0, min(len(line) - 1, i + k))] for k in (-1, 0, 1, 2)]
        r, z = (0.5 * (2 * p[1][n] + (p[2][n] - p[0][n]) * t + (2 * p[0][n] - 5 * p[1][n] + 4 * p[2][n] - p[3][n]) * t * t
                       + (3 * p[1][n] - p[0][n] - 3 * p[2][n] + p[3][n]) * t ** 3) for n in (0, 1))
        a = 2 * math.pi * u - 1.2 * z  # the columns run along the flutes, so an edge between two is a row of triangle sides
        belly = math.exp(-((z - 0.52) / 0.2) ** 2) * (v < 0.65)
        band = math.exp(-((z - 0.9) / 0.07) ** 2) * (v < 0.65)
        r += -0.028 * belly * abs(math.sin(12 * (a + 1.2 * z))) + 0.03 * band * math.sin(9 * a + 14 * z) * math.sin(9 * a - 14 * z)
        return [max(r, 0) * math.cos(a), max(r, 0) * math.sin(a), z]

    skin = Skin("urn", "bronze")
    skin.sheet(across, down, at)
    return write("urn", [skin], {"bronze": ([0.30, 0.20, 0.11], 0.35)})


def scene(stones):
    dice = random.Random(7)
    wood, house, lumps, vase, green = tree(), hut(), [stone(n) for n in range(3)], urn(), bush()

    def thing(name, look, mesh, high, at, yaw=0, kind="free"):
        """It stands with its lowest place at `at`."""
        grown = high / mesh["size"][2]
        size = near(mul(mesh["size"], grown))
        look = {"look": look} if look else {}                        # without one it has the colours of its file
        return {"name": name, "class": kind, "size_reason": "a mesh to look at", "size": size, "at": near([at[0], at[1], at[2] + size[2] / 2]),
                "yaw": yaw, **look, "build": {"kind": "mesh", "file": mesh["file"], "digest": mesh["digest"]}}

    def copies(name, of, rows, box):
        yaws = [(math.sin(r[1] / 2), math.cos(r[1] / 2)) for r in rows]
        table = {"id": {"u32": list(range(1, len(rows) + 1))}, "variant": {"u32": [r[3] for r in rows]},
                 "rest_place": {"vec3": [near([r[0][0], r[0][1], r[0][2] - box[2] / 2]) for r in rows]},
                 "rest_turn": {"turn": [near([0, 0, s, c], 6) for s, c in yaws]}, "scale": {"f32": [round(r[2], 4) for r in rows]}}
        return {"name": name, "class": "free", "size_reason": "many meshes to look at", "size": box, "at": [0, 0, box[2] / 2], "look": "stone",
                "build": {"kind": "copies", "of": of, "table": table}}

    models = {f"lump_{n}": [thing(f"lump_{n}_body", "stone", lump, 0.8, [0, 0, -0.06])] for n, lump in enumerate(lumps)}
    models["wood"] = [thing("wood_body", None, wood, 8, [0, 0, -0.1])]
    models["shrub"] = [thing("shrub_body", None, green, 1.7, [0, 0, 0])]
    rubble = []
    while len(rubble) < stones:
        x, y = dice.gauss(0, 5), dice.uniform(-7, 14)
        if abs(x - 0.4) > 1.0 + 0.12 * (y + 7) or y > 7:
            rubble.append(([x, y, 0], dice.uniform(0, 6.28), 0.12 + 0.9 * dice.random() ** 4, dice.randrange(3)))
    woods = [([-4.6, 5.5, 0], 0.4, 1.0, 0), ([5.6, 9, 0], 2.1, 1.15, 0), ([-7.5, 13, 0], 4.0, 1.2, 0), ([1.5, 17, 0], 5.2, 1.0, 0), ([-1.8, 21, 0], 1.2, 1.25, 0)]
    shrubs = [([-1.7, 0.6, 0], 0.3, 0.75, 0), ([-2.9, 3.4, 0], 2.2, 1.1, 0), ([3.2, 4.6, 0], 4.4, 1.0, 0), ([4.6, 6.2, 0], 1.1, 1.3, 0), ([-6.2, 9, 0], 5.0, 1.4, 0)]
    solid = lambda name, look, size, at: {"name": name, "class": "stage", "size_reason": "it carries the rest", "size": size, "at": at, "look": look}
    return {
        "schema": "rendom.scene/1", "name": "meshes", "frame": [1080, 1920], "seed": 5, "models": models,
        "objects": [
            thing("vase", "bronze", vase, 1.5, [0.35, -3.4, 0.62], 20),
            solid("plinth", "stone", [0.95, 0.95, 0.62], [0.35, -3.4, 0.31]),
            thing("hut", None, house, 6.4, [0.6, 9.5, 0], -14),
            copies("rubble", ["lump_0", "lump_1", "lump_2"], rubble, [40, 40, 2]),
            copies("trees", ["wood"], woods, [40, 50, 12]),
            copies("shrubs", ["shrub"], shrubs, [40, 50, 3]),
            solid("ground", "wet", [80, 80, 0.4], [0, 10, -0.2]) | {"build": {"kind": "plane"}},
        ],
        "looks": {
            "moon": {"kind": "light.key", "values": {"direction": [-0.62, 0.55, 0.42], "colour": [0.72, 0.82, 1.0], "strength": 4.2}},
            "sky": {"kind": "light.sky", "values": {"low": [0.10, 0.12, 0.17], "high": [0.015, 0.025, 0.06], "fill": [0.06, 0.08, 0.12]}},
            "stone": {"kind": "material.rock"},
            "bronze": {"kind": "material.metal"},
            "wet": {"kind": "material.plain", "values": {"colour": [0.03, 0.03, 0.033], "roughness": 0.16}},
        },
        "shots": [{"name": "main", "from": 0, "to": 3, "camera": [{"at": 0, "pos": [0, -9.5, 1.7], "target": [0.1, 6, 2.6], "vfov": 38}]}],
    }


if __name__ == "__main__":
    text = json.dumps(scene(int(sys.argv[1]) if len(sys.argv) > 1 else 400)) + "\n"
    (HERE / "meshes.scene.json").write_text(text, encoding="utf-8", newline="\n")
    (HERE / "time.json").write_text(json.dumps({"rate": [24, 1], "end": 144000, "strikes": {}}) + "\n", encoding="utf-8", newline="\n")
