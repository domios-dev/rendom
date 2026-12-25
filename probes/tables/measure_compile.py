"""Measure net new crate count, transitive licenses, and TRUE clean release compile time (-j 4)
for each table format dependency relative to the existing rendom-core/rendom-scene baseline.

Sets both CARGO_TARGET_DIR and CARGO_BUILD_BUILD_DIR to a fresh temp folder (overriding
~/.cargo/config.toml build.build-dir) and verifies the compiled crate count from cargo stderr.
"""
import sys
sys.dont_write_bytecode = True

import json
import os
import shutil
import subprocess
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(ROOT, "Cargo.toml")
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "C:/Developer/art-engine-refs/beat12-bench"
TMP_TARGET = os.path.join(OUT_DIR, "_compile_target")

CASES = [
    ("base_rtab", []),
    ("fmt_flatbuffers", ["fmt-flatbuffers"]),
    ("fmt_gltf", ["fmt-gltf"]),
    ("fmt_zstd", ["fmt-zstd"]),
    ("fmt_npy", ["fmt-npy"]),
    ("fmt_arrow", ["fmt-arrow"]),
    ("fmt_parquet", ["fmt-parquet"]),
    ("fmt_usd", ["fmt-usd"]),
]


def crate_tree(features):
    cmd = ["cargo", "tree", "--manifest-path", MANIFEST, "--no-default-features", "--prefix", "none", "--format", "{p} | {l}"]
    if features:
        cmd += ["--features", ",".join(features)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    crates = {}
    for line in out.splitlines():
        if " | " not in line:
            continue
        pkg, lic = line.split(" | ", 1)
        pkg = pkg.strip()
        lic = lic.replace(" (*)", "").strip()
        if pkg.startswith(("table-probes ", "rendom-")):
            continue
        crates[pkg] = lic
    return crates


def compile_clean(features):
    if os.path.exists(TMP_TARGET):
        shutil.rmtree(TMP_TARGET, ignore_errors=True)
    os.makedirs(TMP_TARGET, exist_ok=True)
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = TMP_TARGET
    env["CARGO_BUILD_BUILD_DIR"] = TMP_TARGET
    env["RUSTC_WRAPPER"] = ""
    env["CARGO_BUILD_RUSTC_WRAPPER"] = ""
    cmd = ["cargo", "build", "--release", "--manifest-path", MANIFEST, "--no-default-features", "-j", "4"]
    if features:
        cmd += ["--features", ",".join(features)]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    dt = time.perf_counter() - t0
    compiled = sum(1 for l in p.stderr.splitlines() if "Compiling " in l)
    shutil.rmtree(TMP_TARGET, ignore_errors=True)
    return dt, compiled


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    base_crates = crate_tree([])
    base_time, base_compiled = compile_clean([])
    print(f"base (rendom-core/scene + memmap2): {len(base_crates)} crates (compiled {base_compiled}), clean release (-j 4) = {base_time:.2f} s", flush=True)
    results = {
        "base_rtab": {
            "total_crates": len(base_crates),
            "net_new_crates": 0,
            "compiled_units": base_compiled,
            "clean_release_s": base_time,
            "delta_compile_s": 0.0,
            "new_licenses": sorted(set(base_crates.values()) - {""}),
        }
    }
    for name, feats in CASES[1:]:
        crates = crate_tree(feats)
        new_pkgs = {k: v for k, v in crates.items() if k not in base_crates}
        dt, compiled = compile_clean(feats)
        new_lics = sorted(set(new_pkgs.values()) - {""})
        delta = dt - base_time
        print(f"{name:16s} total={len(crates):3d} (+{len(new_pkgs):2d} new, compiled {compiled:3d}) | clean={dt:6.2f} s ({delta:+6.2f} s) | licenses: {', '.join(new_lics)}", flush=True)
        results[name] = {
            "total_crates": len(crates),
            "net_new_crates": len(new_pkgs),
            "compiled_units": compiled,
            "clean_release_s": dt,
            "delta_compile_s": delta,
            "new_licenses": new_lics,
        }
    with open(os.path.join(OUT_DIR, "compile_results.json"), "w") as f:
        json.dump(results, f, indent=2)
