"""The hard case: the finished tower at night, 100,000 stones in flight around it and 2,000,000 lit grains of dust.

    python examples/hardcase/make_hardcase.py                               writes hardcase.scene.json, tables/ and shaders/ here
    python examples/hardcase/make_hardcase.py --stones 1000000 --points 0   a limit: writes stones1000000_points0.scene.json
    python examples/hardcase/make_hardcase.py --still                       everything rests but the camera: a test of steadiness
    rendom render final --scene examples/hardcase/hardcase.scene.json   48 frames

Needs numpy. The tower comes from tests/fixtures/tower. All sizes in metres.
"""
import argparse, json, shutil, sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from rendom_table import write_table

TOWER = np.array([14.0, 4.0, 0.0])
WATER = -13.0
LOW, HIGH = np.array([-16.0, -62.0, WATER]), np.array([44.0, 34.0, 45.0])      # the box of dusty air


def along_a_curve(p, low, high):
    """Neighbours in the table are neighbours in space (Morton order): the card works faster, the picture is the same."""
    q = ((p - low) / (high - low) * 1023).clip(0, 1023).astype(np.uint64)
    key = np.zeros(len(p), np.uint64)
    for bit in range(10):
        for axis in range(3):
            key |= ((q[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return np.argsort(key, kind="stable")


def table(name, columns, **parameters):
    return write_table(str(HERE), name, columns, parameters, script="make_hardcase.py")


def stones(count, dice):
    """Chips of slate that sweep around the tower on flat arcs, in streams of different size with clear air between
    them. All of them fly for the whole film."""
    streams = 26
    share = dice.random(streams) ** 2 + 0.05
    own = dice.choice(streams, count, p=share / share.sum())
    radius = (12.0 + 26.0 * dice.random(streams) ** 1.2)[own]
    height = (WATER + 5.0 + 46.0 * dice.random(streams))[own]
    thick = (0.9 + 2.6 * share / share.max())[own]
    # along its way a stream has thick places, and it climbs
    angle = dice.uniform(0, 2 * np.pi, streams)[own] + dice.normal(0, 0.75, count)
    knots = np.sin(angle * 5 + own) * 0.12 + np.sin(angle * 13 + 2 * own) * 0.05
    height = height + 4.0 * np.sin(angle + own) + thick * dice.normal(0, 1.0, count)
    radius = np.maximum(radius + thick * dice.normal(0, 1.2, count), 10.5)
    angle, sweep = angle + knots, dice.uniform(0.35, 0.75, streams)[own] + dice.normal(0, 0.05, count)
    # a sixth has left the streams
    lost = dice.random(count) < 0.16
    radius = np.where(lost, 10.5 + 32.0 * dice.random(count) ** 1.3, radius)
    height = np.where(lost, WATER + 1.0 + 60.0 * dice.beta(1.5, 1.9, count), height)
    height = np.maximum(height, WATER + 0.8 + dice.random(count) ** 2)
    ring = lambda a, r, z: np.stack([TOWER[0] + r * np.cos(a), TOWER[1] + r * np.sin(a), z], 1)
    start = ring(angle, radius * dice.uniform(1.0, 1.1, count), height - dice.uniform(0.0, 3.0, count))
    end = ring(angle + sweep, radius, height)
    # many chips and few blocks
    long = 0.06 + 0.50 * dice.random(count) ** 9
    size = np.stack([long, long * dice.uniform(0.5, 0.9, count), long * dice.uniform(0.18, 0.5, count)], 1)
    turn = dice.normal(size=(count, 4))
    turn /= np.linalg.norm(turn, axis=1, keepdims=True)
    arrive = np.sort(dice.integers(0, 60_000, count)).astype(np.int32)         # they land long after the last frame
    middle = 0.5 * (end.min(0) + end.max(0))
    where = table(f"stones_{count}", {
        "id": ("u32", np.arange(1, count + 1)), "seed": ("u32", dice.integers(0, 2**31, count)),
        "rest_place": ("vec3", end - middle), "full_size": ("vec3", size), "rest_turn": ("turn", turn),
        "start_place": ("vec3", start - middle), "arrive": ("i32", arrive), "lift": ("f32", dice.uniform(0.5, 3.0, count)),
        "spin": ("vec3", dice.uniform(-9.0, 9.0, (count, 3))),
    }, count=count)
    fly = {"name": "fly", "operator": "arrival", "set": {"land": "storm.ends", "flight": 4.0, "power": 1.0}}
    return dict(name="storm", at=middle.tolist(), size=(end.max(0) - end.min(0) + 0.7).tolist(), look="slate_wall",
                build=dict(kind="pieces", table=where, operators=[fly])), "stone"


def waves(p, dice, long, count=10):
    """A sum of waves in all directions, about -1 to 1."""
    ways = dice.normal(size=(count, 3)) * (1.0, 1.0, 1.9)
    ways *= (2 * np.pi / (long * 1.5 ** dice.uniform(-1, 1, count)) / np.linalg.norm(ways, axis=1))[:, None]
    return np.sin(p @ ways.T + dice.uniform(0, 2 * np.pi, count)).sum(1) / np.sqrt(count / 2)


def drifts(count, dice):
    """Places in the box: thick drifts and thin streams that wind around the tower, and empty places between them. More
    of them behind the tower, against the light, and few before its windows."""
    found, seeds = [], dice.integers(0, 2**31, 3)
    while sum(map(len, found)) < count:
        p = dice.uniform(LOW, HIGH, (400_000, 3))
        side, far = p[:, 0] - TOWER[0], p[:, 1] - TOWER[1]
        radius, angle = np.hypot(side, far), np.arctan2(far, side)
        # around the tower the air turns: the pattern is wound up, the more the nearer
        turn = angle + 26.0 / (radius + 7.0) + 0.03 * p[:, 2]
        wound = np.stack([radius * np.cos(turn), radius * np.sin(turn), p[:, 2] - 2.2 * angle], 1)
        large = waves(wound, np.random.default_rng(seeds[0]), 24.0)
        bent = wound + large[:, None] * (5.0, -4.0, 2.5)
        sum_ = large + 0.8 * waves(bent, np.random.default_rng(seeds[1]), 8.0) + 0.5 * waves(bent, np.random.default_rng(seeds[2]), 2.8)
        thick = np.exp(1.35 * sum_)
        before = (far < -4.0) & (np.abs(side) < 9.0 + 0.1 * -far) & (p[:, 2] > -2.0)
        thick *= np.where(before, 0.28, 1.0) * np.where(far > 0.0, 1.5, 1.0)
        found.append(p[dice.random(len(p)) * 45.0 < thick])
    return np.concatenate(found)[:count]


def dust(count, dice, still):
    place = drifts(count, dice)
    place = place[along_a_curve(place, LOW, HIGH)]
    middle = 0.5 * (LOW + HIGH)
    where = table(f"dust_{count}", {
        "id": ("u32", np.arange(1, count + 1)), "seed": ("u32", dice.integers(0, 2**31, count)),
        "rest_place": ("vec3", place - middle), "air_place": ("vec3", np.zeros((count, 3))), "rest_radius": ("f32", 0.003 + 0.013 * dice.random(count) ** 16),
    }, count=count)
    air = [{"name": "wind", "operator": "drift", "set": {"wind": [0.55, -0.25, 0.12], "air": (HIGH - LOW).tolist(), "edge": 5.0}},
           {"name": "eddies", "operator": "noise", "inputs": ["wind"], "set": {"amount": 1.6, "swirl": 7.0, "period": 3.0}}]
    return dict(name="dust", at=middle.tolist(), size=(HIGH - LOW).tolist(), look="window_dust",
                build=dict(kind="points", table=where, operators=[] if still else air)), "dust"


def main():
    words = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    words.add_argument("--stones", type=int, default=100_000)
    words.add_argument("--points", type=int, default=2_000_000)
    words.add_argument("--still", action="store_true")
    asked = words.parse_args()
    dice = np.random.default_rng(1868)

    scene = json.loads((ROOT / "tests/fixtures/tower/tower.scene.json").read_text())
    for folder in ("tables", "shaders"):
        (HERE / folder).mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "tests/fixtures/tower/shaders/field.slang", HERE / "shaders/field.slang")
    for thing in scene["objects"]:
        for step in thing["build"].get("operators", []):
            step["set"]["land"] = "tower.stood"
        if "table" in thing["build"]:
            columns = json.loads((ROOT / "tests/fixtures/tower" / thing["build"]["table"]["file"]).read_text())["columns"]
            columns.pop("birth", None)      # the tower stands from the first frame on
            thing["build"]["table"] = table(thing["name"], {n: next(iter(c.items())) for n, c in columns.items()})

    usual = asked.stones == 100_000 and asked.points == 2_000_000
    name = "hardcase" if usual else f"stones{asked.stones}_points{asked.points}"
    if asked.still:
        name, asked.stones = "still", 0
    scene["name"] = name
    if asked.stones:
        thing, thing["class"] = stones(asked.stones, dice)
        scene["objects"].append(thing)
    if asked.points:
        thing, thing["class"] = dust(asked.points, dice, asked.still)
        scene["objects"].append(thing)
        scene["looks"]["window_dust"] = {"kind": "material.dust", "values": {"bright": 4.0}}
    scene["tracks"] = {"tower_pane.glow": [{"at": 0, "value": 2.6}]}
    camera = lambda at, pos, target: {"at": at, "ease": "smooth", "pos": pos, "target": target, "vfov": 35.0, "focus": 108.0, "aperture": 0.42}
    scene["shots"] = [{"name": "main", "from": 0, "to": 2.0, "shutter": 0.5, "camera": [
        camera(0, [0.0, -104.0, -8.4], [13.0, 4.0, -2.6]), camera(2.0, [2.6, -102.6, -8.0], [13.2, 4.0, -2.0])]}]
    looks = scene["looks"]
    looks["key_light"]["values"]["strength"] = 0.12
    looks["rim_light"]["values"]["strength"] = 0.035
    looks["tower_pane"]["values"]["cast"] = 16.0
    looks["fog"]["values"]["halo"] = 0.012
    looks["night"]["values"]["fill"] = [0.0025, 0.0045, 0.0100]
    looks["finish"]["values"] = {"exposure": 0.8, "focus": 1.0, "soften": 1.0, "calm_water": 1.0}
    (HERE / f"{name}.scene.json").write_text(json.dumps(scene, indent=1))
    print(HERE / f"{name}.scene.json")


main()
