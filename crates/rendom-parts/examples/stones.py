"""Rows of stones as wide as the object, cut in other places for every seed."""
import random


def table(size, seed, courses):
    dice = random.Random(int(seed))
    width, depth, height = size
    tall = height / courses
    ids, places, sizes = [], [], []
    for row in range(int(courses)):
        x = -width / 2
        while x < width / 2 - 0.01:
            wide = min(dice.uniform(0.6, 1.4) * tall * 2, width / 2 - x)
            ids.append(len(ids) + 1)
            places.append((x + wide / 2, 0, (row + 0.5) * tall - height / 2))
            sizes.append((wide, depth, tall))
            x += wide
    return {"id": ("u32", ids), "rest_place": ("vec3", places), "full_size": ("vec3", sizes)}
