"""Writes the tables of docs/measurements.md from results/*.json, between <!-- name --> and <!-- /name --> marks."""
import json, re, sys
from pathlib import Path
here = Path(__file__).parent; R = here / "results"
def J(n): return json.loads((R / f"{n}.json").read_text())
def mp(x, d=2): return f"{x['median']:.{d}f} / {x['p95']:.{d}f}"
SIZES = [("S", 3000), ("L", 100000)]
def passes(q, extra=()):
    o = ["| Boxes | Time samples | Variant | Build, ms per sample | Trace, ms per sample | Frame on the GPU, ms | Frame wall, ms | CPU recording, ms |", "|---|---|---|---|---|---|---|---|"]
    for s, n in SIZES:
        for t in (1, 8, 16):
            for v in J(f"{q}_{s}_{t}")["variants"]:
                m = v["ms_per_time_sample"]
                o.append(f"| {n:,} | {t} | {v['variant']} | {mp(m['build'],3)} | {mp(m['trace'],3)} | {mp(v['frame_gpu_ms'])} | {mp(v['frame_wall_ms'])} | {mp(v['cpu_record_ms'])} |")
    return o
def memory():
    o = ["| Boxes | Variant | Structures, MB | Scratch, MB | Input for the build, MB |", "|---|---|---|---|---|"]
    for s, n in SIZES:
        for v in J(f"accel_{s}_8")["variants"]:
            m = v["memory_bytes"]; f = lambda *k: f"{sum(m.get(x, 0) for x in k)/1e6:.2f}"
            o.append(f"| {n:,} | {v['variant']} | {f('blas','tlas')} | {f('blas_scratch','tlas_scratch')} | {f('geometry','indices')} |")
    return o
def pictures():
    o = ["| Boxes | wgpu variant | Pixels that differ from ash | by more than 1/255 | Largest difference |", "|---|---|---|---|---|"]
    for s, n in SIZES:
        for p in J(f"api_{s}_8")["pictures"]:
            d = p["against the same strategy on ash"]; o.append(f"| {n:,} | {p['variant']} | {d['pixels']:,} | {d['by_more_than_1/255']:,} | {d['largest']:.3f} |")
    return o
def compile_():
    d = J("compile"); o = [f"Lines in the shader: {d['lines']}, of them {d['film_lines']} in the film's file. Opening the compiler library once per process: Slang {d['open_slang_ms']:.0f} ms, shaderc {d['open_shaderc_ms']:.0f} ms.", "",
         "| Language | Optimizer | Source to SPIR-V, ms | Driver, cold, ms | Driver, cold, its optimizer off, ms | One line changed to ready pipeline, ms | Driver's cache, ms | Our cache file, ms | SPIR-V, KB |", "|---|---|---|---|---|---|---|---|---|"]
    for v in d["languages"]:
        o.append(f"| {v['language']} | {'on' if v['optimize'] else 'off'} | {mp(v['source_to_spirv_ms'],1)} | {mp(v['driver_cold_ms'],0)} | {mp(v['driver_cold_no_optimizer_ms'],0)} | {mp(v['one_line_change_to_pipeline_ms'],0)} | {mp(v['driver_cache_ms'],1)} | {mp(v['own_cache_file_ms'],1)} | {v['spirv_bytes']/1024:.0f} |")
    return o
def errors():
    o = []
    for m in J("compile")["mistakes"]:
        cut = lambda t: re.sub(r"[A-Z]:[\\/][^\n:]*?[\\/]compile[\\/]", ".../out/compile/", t or "").strip()
        o += [f"**{m['mistake']}**, really at `{m['really_at']}`", "", "Slang:", "```text", cut(m["slang"]), "```", "GLSL (shaderc):", "```text", cut(m["glsl"]), "```", ""]
    return o
def timing():
    o = ["| Boxes | Time samples | clear | move | build | trace | Sum of passes | Whole, two timestamps only | Wall, all timestamps | Wall, none |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s, n in SIZES:
        for t in (1, 8, 16):
            d = J(f"timing_{s}_{t}"); p = d["passes_ms"]
            o.append(f"| {n:,} | {t} | " + " | ".join(mp(p[k], 3) for k in ("clear", "move", "tlas", "trace")) + f" | {mp(d['sum_of_passes_ms'])} | {mp(d['whole_with_two_timestamps_only_ms'])} | {mp(d['wall_with_all_timestamps_ms'])} | {mp(d['wall_without_timestamps_ms'])} |")
    return o
def gentle():
    o = []
    for f in ("gentle_L_100", "gentle_L_100_two"):
        d = J(f); o += [f"{d['depth']} submission(s) waiting on the card at most. The second process alone: {mp(d['second_process_alone_ms'])} ms, worst {d['second_process_alone_ms']['max']:.2f} ms.", "",
          "| Queue | Global priority | Target, ms | Submissions | Longest submission, ms | Worst, ms | Frame wall, ms | Against whole | Second process waits, ms | Worst, ms |", "|---|---|---|---|---|---|---|---|---|---|"]
        for v in d["settings"]:
            if v["target_ms"] == "whole": base = v["frame_wall_ms"]["median"]
            o.append(f"| {v['queue']} | {v['priority']} | {v['target_ms']} | {v['submissions']['median']:.0f} | {mp(v['longest_submission_ms'],1)} | {v['longest_submission_ms']['max']:.1f} | {mp(v['frame_wall_ms'],1)} | {100*(v['frame_wall_ms']['median']/base-1):+.0f} % | {mp(v['second_process_ms'])} | {v['second_process_ms']['max']:.2f} |")
        o.append("")
    return o
def same():
    o = []
    for s, n in SIZES:
        o += [f"{n:,} boxes, 8 time samples:", "", "| Case | Identical | Differing pixels, by more than 1/255, largest | SHA-256 of the raw pixels |", "|---|---|---|---|"]
        for c in J(f"same_{s}")["cases"]:
            a = c.get("apart"); w = "" if not a or not a["pixels"] else f"{a['pixels']:,}, {a['by_more_than_1/255']:,}, {a['largest']:.3g}"
            o.append(f"| {c['case']} | {'' if 'identical' not in c else 'yes' if c['identical'] else '**no**'} | {w} | `{c['sha256']}` |")
        o.append("")
    return o
def mb(v, *k): return sum(v["memory_bytes"].get(x, 0) for x in k) / 1e6
def pieces():
    d = J("pieces"); o = ["| Boxes | 90 % landed are | Move, ms per sample | Build, ms per sample | Trace, ms per sample | Frame of 8 samples, GPU ms | Built once, ms | Structures, MB | Scratch while drawing, MB |", "|---|---|---|---|---|---|---|---|---|"]
    how = {"rebuilt": "rebuilt with the rest", "second": "in a second structure", "mesh": "one mesh in the first"}
    for v in d["variants"]:
        m = v["ms_per_time_sample"]; once = v["still_built_once_ms"]
        o.append(f"| {v['boxes']:,} | {how[v['variant'].split()[1]]} | {mp(m['move'],3)} | {mp(m['build'],3)} | {mp(m['trace'],3)} | {mp(v['frame_gpu_ms'])} | {f'{once:.1f}' if once else ''} | {mb(v,'moving_structure','still_structure'):.0f} | {mb(v,'moving_scratch'):.0f} |")
    return o
def dust():
    ps = ("move", "build", "trace", "dust light", "dust move", "dust build", "dust splat", "dust add")
    o = ["| Time samples | Dust | " + " | ".join(ps) + " | Frame, GPU ms | Dust memory, MB |", "|---" * (len(ps) + 4) + "|"]
    for t in (8, 16):
        for v in J(f"dust_{t}")["variants"]:
            p = v["passes_ms_per_frame"]
            o.append(f"| {t} | {v['variant'][5:]} | " + " | ".join(mp(p[k]) if k in p else "" for k in ps) + f" | {mp(v['frame_gpu_ms'])} | {mb(v,'dust_data','dust_structure','dust_scratch'):.0f} |")
    return o
def looks():
    o = ["| Time samples | Dust | Mean brightness | Noise: RMS between two seeds | Error: RMS against 128 samples |", "|---|---|---|---|---|"]
    for t in (8, 16):
        for l in J(f"dust_{t}")["looks"]: o.append(f"| {t} | {l['dust'].lower()} | {l['mean_brightness']:.4f} | {l['rms_between_two_seeds']:.4f} | {l['rms_against_128_samples']:.4f} |")
    return o
def smi(n): return lambda: ["```text", (R / f"nvidia-smi_{n}.txt").read_text().strip(), "```"]
T = {"api": lambda: passes("api"), "pictures": pictures, "accel": lambda: passes("accel"), "memory": memory, "pipeline": lambda: passes("pipeline"), "field": lambda: passes("field"),
     "compile": compile_, "errors": errors, "timing": timing, "gentle": gentle, "same": same, "pieces": pieces, "dust": dust, "looks": looks, "smi_before": smi("before"), "smi_after": smi("after")}
if __name__ == "__main__":
    if len(sys.argv) > 1: print("\n".join(T[sys.argv[1]]())); sys.exit()
    p = here.parent / "docs/measurements.md"; s = p.read_text(encoding="utf8")
    for k, f in T.items():
        a, b = f"<!-- {k} -->", f"<!-- /{k} -->"
        assert a in s and b in s, k
        s = s[:s.index(a) + len(a)] + "\n" + "\n".join(f()).rstrip() + "\n" + s[s.index(b):]
    p.write_text(s, encoding="utf8", newline="\n")
