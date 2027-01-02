"""Independently recapture one moving case and a static camera control."""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from .capture import capture, job_path, layout, output_path, path_options, read_rgb, reference, write_json
from .measure import frame_images, measure


def scores(job, count):
    return measure(frame_images(job / "fast" / "frames", count),
                   frame_images(job / "reference" / "frames", count))[0]


def check_projection():
    from .scenes import VFOV, camera_keys
    from math import radians, tan

    width, count, pace = 3840, 16, 0.5
    aspect = 16 / 9
    pose = ([0, -7, 0], [0, 0, 0])
    full = camera_keys(pose, width, count, pace, 1)
    assert full[0]["vfov"] == VFOV
    for side in (2, 4):
        for y in range(side):
            for x in range(side):
                keys = camera_keys(pose, width, count, pace, 1, side, (x, y))
                for frame, tile in zip(full, keys, strict=True):
                    wide = tan(radians(frame["vfov"]) / 2)
                    cropped = tan(radians(tile["vfov"]) / 2)
                    expected = [
                        wide * (2 * frame["shift"][0] + aspect * (2 * x / side - 1)),
                        wide * (2 * frame["shift"][1] + (1 - 2 * y / side)),
                    ]
                    actual = cropped * (2 * tile["shift"][0] - aspect), cropped * (2 * tile["shift"][1] + 1)
                    assert np.allclose(actual, expected, rtol=0, atol=1e-12), (side, x, y, actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    path_options(parser)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--repeat-from", type=Path, help="Reuse an independent capture of the exact repeat case")
    parser.add_argument("--projection-only", action="store_true")
    args = parser.parse_args()
    args.tile_side = None
    args.raw_spool = None
    check_projection()
    print("Off-axis tile corner projections agree for both layouts.", flush=True)
    if args.projection_only:
        return
    if not args.exe or args.frames < 3 or args.batch < 1:
        parser.error("--exe, positive --batch, and at least three frames are required")
    args.exe, args.out = args.exe.resolve(strict=True), output_path(args)
    width, view, pace = 1920, "twigs", 0.1
    original = job_path(args.out, view, width, pace)
    proof = args.out / "proof"
    first = scores(original, args.frames)
    if args.repeat_from:
        repeat = job_path(args.repeat_from.resolve(), view, width, pace)
        base = repeat / "fast" / "scene.json"
    else:
        repeat = proof / "repeat"
        base, scene, pose, zoom = layout(repeat, width, args.frames, view, pace)
        frames = list(range(args.frames))
        capture(args, base, base.parent / "frames", frames)
        reference(args, repeat, base, scene, pose, zoom, width, pace, frames)
    second = scores(repeat, args.frames)
    differences = {}
    for key in ("blink_patches", "excess_luma"):
        differences[key] = abs(first[key] - second[key]) / max(first[key], second[key], 1e-12)
        if differences[key] > 0.05:
            raise RuntimeError(f"Independently rendered {key} differs by {differences[key]:.2%}")
    max_reference_code_difference = 0
    for i in range(args.frames):
        relative = Path("reference/frames") / f"f_{i:05}.png"
        a, b = read_rgb(original / relative), read_rgb(repeat / relative)
        max_reference_code_difference = max(max_reference_code_difference, int(np.max(np.abs(a.astype(np.int16) - b))))
    frame = args.frames // 2
    proof.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=proof) as folder:
        capture(args, base, Path(folder), [frame])
        alone = read_rgb(Path(folder) / f"f_{frame:05}.png")
        sequence = read_rgb(base.parent / "frames" / f"f_{frame:05}.png")
        if not np.array_equal(alone, sequence):
            raise RuntimeError("Standalone frame differs from the same frame rendered in a sequence")
    control = proof / "static"
    args.frames = 3
    base, scene, pose, zoom = layout(control, width, args.frames, view, 0)
    capture(args, base, base.parent / "frames", range(args.frames))
    reference(args, control, base, scene, pose, zoom, width, 0, list(range(args.frames)))
    static = scores(control, args.frames)
    if static["blink_patches"] or static["excess_luma"]:
        raise RuntimeError(f"Static camera measured nonzero flicker: {static}")
    write_json(proof / "summary.json", {"case": original.name, "first": first, "repeat": second,
                                        "relative_difference": differences, "standalone_equal": True,
                                        "max_reference_code_difference": max_reference_code_difference,
                                        "static": static})
    print("Repeat, standalone frame and static controls passed.", flush=True)


if __name__ == "__main__":
    main()
