"""Score aligned sequences, export 32 px tiles, and encode review clips."""

import argparse
from collections import deque
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from .capture import LINEAR, PACES, VIEWS, WIDTHS, job_path, output_path, path_options, read_rgb, write_json

TILE = 32
PIECE = 4
LUMA = (0.2126, 0.7152, 0.0722)
REFERENCE_CONTRAST = 0.014
PRESENT = 0.55
ABSENT = 0.28


def luminance(rgb):
    return sum(weight * LINEAR[rgb[:, :, i]] for i, weight in enumerate(LUMA))


def pieces(luma):
    """Fixed 4 px patch contrast; screen motion is checked against the reference."""
    h, w = luma.shape
    padded = np.pad(luma, ((0, -h % PIECE), (0, -w % PIECE)), mode="edge")
    cells = padded.reshape(padded.shape[0] // PIECE, PIECE, padded.shape[1] // PIECE, PIECE)
    return cells.max(axis=(1, 3)) - cells.min(axis=(1, 3))


def tile_sums(image, size):
    h, w = image.shape
    y, x = np.arange(0, h, size), np.arange(0, w, size)
    return np.add.reduceat(np.add.reduceat(image, y, axis=0), x, axis=1)


def measure(candidate, reference, brightness=False):
    """Only measurement uses neighbouring pictures. The renderer never sees them."""
    ring = deque(maxlen=3)
    last = None
    samples = 0
    count = 0
    total_excess = None
    total_blinks = None
    total_eligible = None
    spatial = 0.0
    image_light = reference_light = lower_image = lower_reference = 0.0
    for rgb, ref_rgb in zip(candidate, reference, strict=True):
        image, good = luminance(rgb), luminance(ref_rgb)
        if image.shape != good.shape:
            raise ValueError(f"Frame dimensions differ: {image.shape} vs {good.shape}")
        spatial += np.abs(image - good).mean(dtype=np.float64)
        if brightness:
            image_light += image.mean(dtype=np.float64)
            reference_light += good.mean(dtype=np.float64)
            middle = image.shape[0] // 2
            lower_image += image[middle:].mean(dtype=np.float64)
            lower_reference += good[middle:].mean(dtype=np.float64)
        if last is not None:
            excess = np.maximum(0, np.abs(image - last[0]) - np.abs(good - last[1]))
            tile_excess = tile_sums(excess, TILE).astype(np.float64)
            if total_excess is None:
                total_excess = np.zeros_like(tile_excess)
            total_excess += tile_excess
            samples += 1
        last = image, good
        ring.append((pieces(image), pieces(good)))
        if len(ring) == 3:
            (before, ra), (middle, rb), (after, rc) = ring
            stable = np.minimum(np.minimum(ra, rb), rc)
            strong = np.maximum(np.maximum(ra, rb), rc)
            eligible = (stable >= REFERENCE_CONTRAST) & (stable >= 0.65 * strong)
            blink = eligible & (before >= PRESENT * ra) & (middle <= ABSENT * rb) & (after >= PRESENT * rc)
            eb = tile_sums(eligible.astype(np.int32), TILE // PIECE)
            bb = tile_sums(blink.astype(np.int32), TILE // PIECE)
            if total_blinks is None:
                total_blinks, total_eligible = np.zeros_like(bb), np.zeros_like(eb)
            total_blinks += bb
            total_eligible += eb
        count += 1
    if count < 3:
        raise ValueError("A flicker measurement needs at least three complete aligned frames")
    h, w = image.shape
    actual_rows = np.minimum(TILE, h - TILE * np.arange(total_excess.shape[0]))
    actual_cols = np.minimum(TILE, w - TILE * np.arange(total_excess.shape[1]))
    area = actual_rows[:, None] * actual_cols[None, :]
    mean_excess = total_excess / (area * samples)
    blink_count, eligible_count = int(total_blinks.sum()), int(total_eligible.sum())
    summary = {
        "frames": count, "blink_patches": blink_count, "eligible_patches": eligible_count,
        "blinks_per_1000": 1000 * blink_count / max(1, eligible_count),
        "excess_luma": total_excess.sum().item() / (w * h * samples),
        "tile_excess_p95": float(np.percentile(mean_excess, 95)),
        "spatial_mae": spatial / count,
    }
    if brightness:
        summary.update(mean_luma=image_light / count, reference_mean_luma=reference_light / count,
                       mean_error=image_light / reference_light - 1,
                       lower_half_mean_error=lower_image / lower_reference - 1)
    return summary, zip(np.ndindex(mean_excess.shape), total_blinks.flat, total_eligible.flat, mean_excess.flat, strict=True)


def frame_images(folder, count):
    for frame in range(count):
        yield read_rgb(folder / f"f_{frame:05}.png")


def self_check():
    blank = np.full((32, 32, 3), 255, dtype=np.uint8)
    line = blank.copy()
    line[12:16, 5, :] = 64
    still, _ = measure([line] * 3, [line] * 3)
    assert still["blink_patches"] == 0 and still["excess_luma"] == 0, still
    planted, _ = measure([line, blank, line], [line] * 3)
    assert planted["blink_patches"] == 1 and planted["excess_luma"] > 0, planted
    naturally_moving, _ = measure([line, blank, line], [line, blank, line])
    assert naturally_moving["blink_patches"] == 0 and naturally_moving["excess_luma"] == 0, naturally_moving
    print(json.dumps({"static": still, "planted_blink": planted, "reference_motion": naturally_moving}, indent=2))


def score(root, views, widths, paces, count, label, reference_root):
    tables = root / "metrics" / label
    tables.mkdir(parents=True, exist_ok=True)
    results = []
    for view in views:
        for width in widths:
            for pace in paces:
                job = job_path(root, view, width, pace)
                ref = job_path(reference_root, view, width, pace) / "reference" / "frames"
                source = job / "fast" / "frames"
                values, tiles = measure(frame_images(source, count), frame_images(ref, count))
                identity = {"view": view, "width": width, "pace": pace, "variant": "fast"}
                results.append({**identity, **values})
                print(json.dumps(results[-1]), flush=True)
                with (tables / f"{view}_{width}_{pace:g}_fast.csv").open("w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow(["x", "y", "blink_patches", "eligible_patches", "excess_luma"])
                    writer.writerows((x * TILE, y * TILE, blinks, eligible, f"{excess:.8f}")
                                     for (y, x), blinks, eligible, excess in tiles)
                write_json(tables / "summary.json", results)
    with (tables / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        fields = list(results[0])
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(results)


def video(output, folders, count, width, paired=False):
    """Write all speeds in order at 24 fps with explicit input frame boundaries."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-threads", "4", "-filter_complex_threads", "2"]
    for folder in folders:
        cmd.extend(["-framerate", "24", "-start_number", "0", "-i", str(folder / "f_%05d.png")])
    labels, graphs = [], []
    for i, _ in enumerate(folders):
        graphs.append(f"[{i}:v]trim=end_frame={count},setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
    if paired:
        inputs = []
        for i in range(0, len(labels), 2):
            # Keep the paired review copy within a 4K-wide player. The individual
            # reference/native files retain all pixels for full-size review.
            graphs.append(f"{labels[i]}scale={width // 2}:-2[fast{i}]")
            graphs.append(f"{labels[i + 1]}scale={width // 2}:-2[reference{i}]")
            graphs.append(f"[fast{i}][reference{i}]hstack=inputs=2[p{i}]")
            inputs.append(f"[p{i}]")
        labels = inputs
    graphs.append("".join(labels) + f"concat=n={len(labels)}:v=1:a=0[v]")
    tmp = output.with_name(output.stem + ".tmp.mp4")
    subprocess.run([*cmd, "-filter_complex", ";".join(graphs), "-map", "[v]", "-an", "-c:v",
                    "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "12",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(output)


def encode(root, views, widths, paces, count):
    clips = root / "films"
    clips.mkdir(parents=True, exist_ok=True)
    for view in views:
        for width in widths:
            fast, reference = [
                [job_path(root, view, width, pace) / variant / "frames" for pace in paces]
                for variant in ("fast", "reference")
            ]
            video(clips / f"{view}_{width}_fast.mp4", fast, count, width)
            video(clips / f"{view}_{width}_reference.mp4", reference, count, width)
            video(clips / f"{view}_{width}_side-by-side.mp4",
                  [folder for pair in zip(fast, reference, strict=True) for folder in pair],
                  count, width, paired=True)


def comparison(root, label):
    values = json.loads((root / "metrics" / label / "summary.json").read_text(encoding="utf-8"))
    lines = [
        "# Fast motion comparison", "",
        "Fast is on the left in each paired preview. Both full-size clips are linked separately.",
        "The three runs play in order at 0.1, 0.25, and 0.5 horizontal pixels per frame.", "",
        "| View | Size | Paired preview | Full-size Fast | Full-size 4× reference |",
        "|---|---:|---|---|---|",
    ]
    for view in VIEWS:
        for width in WIDTHS:
            prefix = f"{view}_{width}"
            paired = f"{prefix}_side-by-side.mp4"
            if not (root / "films" / paired).is_file():
                continue
            lines.append(f"| {view} | {width} | [{paired}](films/{paired}) | "
                         f"[{prefix}_fast.mp4](films/{prefix}_fast.mp4) | "
                         f"[{prefix}_reference.mp4](films/{prefix}_reference.mp4) |")
    lines.extend(["", "## Fast baseline", "",
                  "Excess luminance values are scaled by 1,000. Blink rates use reference-eligible patches.", "",
                  "| View | Size | Speed | Returning patches | Blinks per 1,000 | Excess luminance × 1,000 | Tile p95 × 1,000 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for row in values:
        key = row["view"], row["width"], row["pace"]
        if row["variant"] != "fast":
            continue
        lines.append(f"| {key[0]} | {key[1]} | {key[2]:g} | {row['blink_patches']:,} | "
                     f"{row['blinks_per_1000']:.3f} | {1000 * row['excess_luma']:.3f} | "
                     f"{1000 * row['tile_excess_p95']:.3f} |")
    lines.extend(["", f"[Summary CSV](metrics/{label}/summary.csv)",
                  f"[Individual 32 px tile tables](metrics/{label}/)"])
    if (root / "proof" / "summary.json").is_file():
        lines.append("[Repeat, standalone frame and static control](proof/summary.json)")
    if (root / "timing" / "summary.json").is_file():
        lines.append("[Quiet-card timings](timing/summary.json)")
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "encode", "comparison", "self-check"))
    path_options(parser, runner=False)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--view", choices=VIEWS, nargs="+", default=VIEWS)
    parser.add_argument("--width", choices=WIDTHS, type=int, nargs="+", default=WIDTHS)
    parser.add_argument("--pace", choices=(*PACES, 0), type=float, nargs="+", default=PACES)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--label", default="capture")
    args = parser.parse_args()
    if args.action == "self-check":
        self_check()
        return
    args.out = output_path(args)
    if args.action == "score":
        score(args.out, args.view, args.width, args.pace, args.frames, args.label, args.reference or args.out)
    elif args.action == "encode":
        encode(args.out, args.view, args.width, args.pace, args.frames)
    else:
        comparison(args.out, args.label)


if __name__ == "__main__":
    main()
