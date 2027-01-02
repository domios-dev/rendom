"""Follow-up coverage and wet-footprint trials against the frozen AE-246 frames."""

import argparse
import csv
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image

from . import capture as cap
from . import measure, scenes

LINES = ("twigs", "wires")
VIEWS = (*LINES, "wet")
KINDS = {**dict.fromkeys(LINES, ("sample-mask", "sample-weight")), "wet": ("mean-normal", "toksvig")}
TILES = {"twigs": (1536, 192), "wires": (896, 1472), "leaves": (2976, 768), "wet": (1120, 1248)}
SHADERS = Path(__file__).parent
FAST = Path("crates/rendom-render/slang/fast")


def object_id(name):
    value = 0x811c9dc5
    for byte in name.encode("ascii"):
        value = ((value ^ byte) * 0x01000193) & 0xffffffff
    return max(1, value)


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Fast shader anchor changed: {old}")
    return text.replace(old, new)


def shader_tree(target, patches):
    for source in (cap.REPO / "crates").glob("*/slang"):
        for shader in source.rglob("*.slang"):
            rel = shader.relative_to(cap.REPO)
            path = target / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            data = patches[rel].encode("utf-8") if rel in patches else shader.read_bytes()
            path.write_bytes(data)
    return target


def coverage_function(shares):
    cases = "".join(f"    case {object_id(name)}u: return {share:.9f};\n" for name, share in shares.items())
    return f"float probeShare(uint object) {{\n    switch (object) {{\n{cases}    default: return 1.0;\n    }}\n}}\n"


def line_tree(target, variant, shares):
    function = coverage_function(shares)
    if variant == "sample-weight":
        path = FAST / "shade.slang"
        text = (cap.REPO / path).read_text(encoding="utf-8")
        text = replace(text, "#if EDGE_PASS\n[shader(\"compute\")] [numthreads(64, 1, 1)]",
                       function + "#if EDGE_PASS\n[shader(\"compute\")] [numthreads(64, 1, 1)]")
        text = replace(text, "    sum *= dim_scale;", """    sum *= dim_scale;
    float share = probeShare(h.object);
    float3 under = sky_light(st.sky, ray.way) + moon_glow(st.moon, ray.way) + moon_disc(st.moon, ray.way);
    sum = lerp(under, sum, share);""")
        return shader_tree(target, {path: text})

    path = FAST / "raster.slang"
    text = (cap.REPO / path).read_text(encoding="utf-8")
    text = replace(text, "struct VSOut\n", function + "struct VSOut\n")
    text = replace(text, "    nointerpolation uint first_tri : TEXCOORD1;\n};",
                   """    nointerpolation uint first_tri : TEXCOORD1;
    float3 probe_world : TEXCOORD2;
    nointerpolation float probe_share : TEXCOORD3;
};""")
    text = text.replace("    VSOut o;", "    VSOut o = (VSOut)0;\n    o.probe_share = 1.0;")
    text = replace(text, "    o.pos = projectWorld(w);\n    return o;\n}",
                   """    o.pos = projectWorld(w);
#if MODE == 0 || MODE == 4
    o.probe_world = w;
    o.probe_share = probeShare(r.object);
#endif
    return o;
}""", count=text.count("    o.pos = projectWorld(w);\n    return o;\n}"))
    text = replace(text, """[shader("fragment")]
[earlydepthstencil]
uint2 fs_vis(VSOut inp, uint prim_id : SV_PrimitiveID) : SV_Target0
{
    return uint2(inp.packed, inp.first_tri + prim_id);
}""", """struct ProbeVis
{
    uint2 vis : SV_Target0;
    uint mask : SV_Coverage;
};

[shader("fragment")]
ProbeVis fs_vis(VSOut inp, uint prim_id : SV_PrimitiveID, uint incoming : SV_Coverage)
{
    ProbeVis o;
    o.vis = uint2(inp.packed, inp.first_tri + prim_id);
    o.mask = incoming;
    if (inp.probe_share >= 1.0 || incoming == 0u) return o;
    // Rotate the mask rank by a world-fixed phase. Retain at least
    // one available geometrical sample when the line hits the pixel.
    uint3 cell = asuint(int3(floor(inp.probe_world * 320.0)));
    uint h = cell.x * 1597334677u ^ cell.y * 3812015801u ^ cell.z * 2798796415u ^ inp.packed;
    h ^= h >> 16u;
    h *= 2246822519u;
    h ^= h >> 13u;
    float phase = float((h >> 8u) & 0xffffu) / 65536.0;
    uint left = max(1u, uint(floor(float(countbits(incoming)) * inp.probe_share + phase)));
    o.mask = 0u;
    [unroll]
    for (uint j = 0u; j < 4u; ++j)
    {
        uint bit = 1u << ((j + (h & 3u)) & 3u);
        if ((incoming & bit) != 0u && left > 0u)
        {
            o.mask |= bit;
            left -= 1u;
        }
    }
    return o;
}""")
    return shader_tree(target, {path: text})


def make_variant(source_root, out, view, width, pace, variant):
    source = cap.job_path(source_root, view, width, pace) / "fast"
    case = cap.job_path(out, view, width, pace)
    folder = case / variant
    folder.mkdir(parents=True, exist_ok=True)
    original = json.loads((source / "scene.json").read_text(encoding="utf-8"))
    count = len(original["shots"][0]["camera"])
    (folder / "time.json").write_bytes((source / "time.json").read_bytes())
    shaders = None
    if view in LINES:
        scene = {**original, "objects": [], "looks": original["looks"].copy()}
        shares = {}
        h = width * 9 // 16
        if view == "twigs":
            scenes.twigs(scene, folder, h, shares)
        else:
            scenes.wires(scene, folder, h, shares)
        shaders = out / "shaders" / f"{view}_{width}_{variant}"
        if not shaders.is_dir():
            line_tree(shaders, variant, shares)
    else:
        scene = original
        for mesh in source.glob("*.glb"):
            (folder / mesh.name).write_bytes(mesh.read_bytes())
        text = (SHADERS / "wet_footprint.slang").read_text(encoding="utf-8")
        (folder / "wet_surface.slang").write_text(
            text.replace("PROBE_TOKSVIG", "1" if variant == "toksvig" else "0"), encoding="utf-8",
        )
    path = folder / "scene.json"
    cap.write_json(path, scene)
    return path, shaders, count


def render_and_score(args):
    metrics = args.out / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    for view in args.view:
        for width in args.width:
            for pace in args.pace:
                original = cap.job_path(args.source, view, width, pace)
                reference = original / "reference" / "frames"
                for variant in KINDS[view]:
                    case = f"{view}_{width}_{pace:g}_{variant}"
                    path, shaders, count = make_variant(args.source, args.out, view, width, pace, variant)
                    print(case, flush=True)
                    ids = [8] if args.smoke else list(range(count))
                    frames = path.parent / "frames"
                    cap.capture(args, path, frames, ids, shaders)
                    if args.smoke:
                        continue
                    result, tiles = measure.measure(
                        measure.frame_images(frames, count), measure.frame_images(reference, count), brightness=True,
                    )
                    if pace == 0.25:
                        with tempfile.TemporaryDirectory(dir=args.out) as temp:
                            cap.capture(args, path, Path(temp), [8], shaders)
                            name = "f_00008.png"
                            result["standalone_equal"] = bool(np.array_equal(cap.read_rgb(Path(temp) / name), cap.read_rgb(frames / name)))
                    with (metrics / f"{case}.csv").open("w", newline="", encoding="utf-8") as file:
                        writer = csv.writer(file)
                        writer.writerow(["x", "y", "blink_patches", "eligible_patches", "excess_luma"])
                        writer.writerows((x * measure.TILE, y * measure.TILE, blink, eligible, excess)
                                         for (y, x), blink, eligible, excess in tiles)
                    cap.write_json(metrics / f"{case}.json",
                                   dict(view=view, width=width, pace=pace, variant=variant, **result))
                    print(json.dumps(result), flush=True)


def leaf_ablation(args):
    """Keep 4x samples and use the native 4K cutout mip choice for one tile."""
    case = cap.job_path(args.source, "leaves", 3840, 0.25)
    scene = case / "fast" / "ref_1_3.json"
    n = len(json.loads(scene.read_text(encoding="utf-8"))["shots"][0]["camera"])
    folder = args.out / "leaf-mip-ablation"
    folder.mkdir(parents=True, exist_ok=True)
    path = FAST / "raster.slang"
    text = (cap.REPO / path).read_text(encoding="utf-8")
    text = replace(text, "float level = 0.5 * log2(max(foot2, 1e-12));",
                   "float level = 0.5 * log2(max(16.0 * foot2, 1e-12));")
    tree = shader_tree(folder / "shader", {path: text})
    cap.capture(args, scene, folder / "native-mip-4x", range(n), tree)
    x, y = 2880, 540
    files = ("fast", "reference")
    native, reference = (case / f / "frames" for f in files)
    altered = folder / "native-mip-4x"
    def crop(rgb):
        return rgb[y:y + 540, x:x + 960]

    def reduced():
        for rgb in measure.frame_images(altered, n):
            yield cap.srgb(cv2.resize(cap.LINEAR[rgb], (960, 540), interpolation=cv2.INTER_AREA))
    def frozen(source):
        for rgb in measure.frame_images(source, n):
            yield crop(rgb)
    ordinary = measure.measure(frozen(native), frozen(reference), brightness=True)[0]
    native_mips = measure.measure(frozen(native), reduced(), brightness=True)[0]
    reference_change = measure.measure(reduced(), frozen(reference), brightness=True)[0]
    result = dict(tile=[x, y, 960, 540], ordinary_reference=ordinary, native_mips_reference=native_mips,
                  altered_vs_normal_reference=reference_change)
    cap.write_json(folder / "summary.json", result)
    print(json.dumps(result), flush=True)
    tile_x, tile_y = TILES["leaves"]
    width, height = 190, 140
    tile_x -= 75
    tile_y -= 54
    sheet = Image.new("RGB", (4 * width, 3 * height))
    altered_rows = list(reduced())
    for col, frame in enumerate((5, 6, 7, 8)):
        filename = f"f_{frame:05}.png"
        saved = [cap.read_rgb(native / filename), cap.read_rgb(reference / filename)]
        for row, rgb in enumerate(saved):
            sheet.paste(Image.fromarray(rgb[tile_y:tile_y + height, tile_x:tile_x + width]), (col * width, row * height))
        rgb = altered_rows[frame]
        dx, dy = tile_x - x, tile_y - y
        sheet.paste(Image.fromarray(rgb[dy:dy + height, dx:dx + width]), (col * width, 2 * height))
    sheet.resize((sheet.width * 2, sheet.height * 2), Image.Resampling.NEAREST).save(folder / "leaves_same_tile.png")


def review(args):
    with (args.source / "metrics" / "capture" / "summary.json").open(encoding="utf-8") as file:
        baseline = {(x["view"], x["width"], x["pace"]): x for x in json.load(file) if x["variant"] == "fast"}
    rows = []
    for view in args.view:
        for width in args.width:
            for pace in args.pace:
                for variant in KINDS[view]:
                    case = f"{view}_{width}_{pace:g}_{variant}"
                    path = args.out / "metrics" / f"{case}.json"
                    row = json.loads(path.read_text(encoding="utf-8"))
                    base = baseline[view, width, pace]
                    row.update(baseline_blinks=base["blink_patches"], baseline_excess_luma=base["excess_luma"],
                               baseline_spatial_mae=base["spatial_mae"],
                               pass_blink=row["blink_patches"] <= base["blink_patches"] * 2 / 3,
                               pass_picture=row["spatial_mae"] <= base["spatial_mae"],
                               pass_brightness=abs(row["mean_error"]) <= 0.05)
                    rows.append(row)
    cap.write_json(args.out / "summary.json", rows)
    columns = [
        "view", "width", "pace", "variant", "baseline_blinks", "blink_patches",
        "baseline_excess_luma", "excess_luma", "tile_excess_p95",
        "baseline_spatial_mae", "spatial_mae", "mean_luma", "reference_mean_luma",
        "mean_error", "lower_half_mean_error", "pass_blink", "pass_picture", "pass_brightness",
        "standalone_equal",
    ]
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    clips = args.out / "films"
    clips.mkdir(exist_ok=True)
    details = args.out / "detail"
    details.mkdir(exist_ok=True)
    for view in args.view:
        for width in args.width:
            for variant in KINDS[view]:
                inputs = [cap.job_path(args.out, view, width, pace) / variant / "frames" for pace in args.pace]
                target = clips / f"{view}_{width}_{variant}.mp4"
                count = next(row["frames"] for row in rows if row["view"] == view and row["width"] == width)
                if not target.is_file():
                    measure.video(target, inputs, count, width)
        if 3840 in args.width and 0.25 in args.pace:
            original = cap.job_path(args.source, view, 3840, 0.25)
            case = cap.job_path(args.out, view, 3840, 0.25)
            folders = [original / mode / "frames" for mode in ("fast", "reference")]
            folders.extend(case / variant / "frames" for variant in KINDS[view])
            x, y = TILES[view]
            width, height = 190, 140
            x, y = x - 75, y - 54
            sheet = Image.new("RGB", (4 * width, len(folders) * height))
            for row, folder in enumerate(folders):
                for col, frame in enumerate((5, 6, 7, 8)):
                    with Image.open(folder / f"f_{frame:05}.png") as image:
                        sheet.paste(image.crop((x, y, x + width, y + height)), (col * width, row * height))
            sheet.resize((sheet.width * 2, sheet.height * 2), Image.Resampling.NEAREST).save(details / f"{view}_same_tile.png")
    print(f"Published {len(rows)} scored cases, their clips and fixed-tile strips.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Baseline capture (defaults to still-out beside --scene)")
    cap.path_options(parser)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--view", choices=VIEWS, nargs="+", default=VIEWS)
    parser.add_argument("--width", choices=cap.WIDTHS, type=int, nargs="+", default=cap.WIDTHS)
    parser.add_argument("--pace", choices=cap.PACES, type=float, nargs="+", default=cap.PACES)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--leaf-ablation", action="store_true")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.source = (args.source or args.scene.parent / "still-out").resolve()
    args.out = (args.out or args.source / "round2").resolve()
    args.exe = args.exe.resolve(strict=True)
    if args.review:
        review(args)
    elif args.leaf_ablation:
        leaf_ablation(args)
    else:
        render_and_score(args)


if __name__ == "__main__":
    main()
