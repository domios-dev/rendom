"""Measure Python table write times on a copy of beat12 (15 tables, 76,051 pieces)
and Git diff/pack deltas for a 10-row edit on hills_rock (24,225 pieces).

Uses only packages already present (stdlib, numpy, flatbuffers, zstandard).
"""
import sys
sys.dont_write_bytecode = True

import array
import hashlib
import io
import json
import os
import shutil
import statistics
import struct
import subprocess
import time
import zipfile
import numpy as np

BEAT_DIR = sys.argv[1] if len(sys.argv) > 1 else "C:/Developer/art-engine-refs/beat12"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "C:/Developer/art-engine-refs/beat12-bench"
ITERS = 5

KIND_DTYPE = {
    "u32": np.dtype("<u4"),
    "i32": np.dtype("<i4"),
    "f32": np.dtype("<f4"),
    "vec3": np.dtype("<f4"),
    "vec4": np.dtype("<f4"),
    "turn": np.dtype("<f4"),
}
KIND_ID = {"u32": 0, "i32": 1, "f32": 2, "vec3": 3, "vec4": 4, "turn": 5}
GLTF_COMP = {"u32": 5125, "i32": 5125, "f32": 5126, "vec3": 5126, "vec4": 5126, "turn": 5126}
GLTF_TYPE = {"u32": "SCALAR", "i32": "SCALAR", "f32": "SCALAR", "vec3": "VEC3", "vec4": "VEC4", "turn": "VEC4"}


def align16(n: int) -> int:
    return (n + 15) & ~15


def load_tables(beat_dir: str):
    scene = json.load(open(os.path.join(beat_dir, "beat12.scene.json")))
    tables = []
    for o in scene["objects"]:
        b = o.get("build", {})
        t = b.get("table")
        if isinstance(t, dict) and "file" in t:
            tf = json.load(open(os.path.join(beat_dir, t["file"])))
            np_cols = {}
            list_cols = {}
            for k, v in tf["columns"].items():
                kind, vals = next(iter(v.items()))
                arr = np.asarray(vals, dtype=KIND_DTYPE[kind])
                np_cols[k] = (kind, arr)
                list_cols[k] = (kind, vals)
            tables.append((o["name"], tf["maker"], np_cols, list_cols))
    return tables


def write_json_kit(maker, np_cols) -> bytes:
    def f(a):
        return np.round(np.asarray(a, float), 4).tolist()
    d = {
        "schema": "rendom.table/1",
        "maker": maker,
        "columns": {
            k: {t: (v.astype(int).tolist() if t in ("u32", "i32") else f(v))}
            for k, (t, v) in np_cols.items()
        },
    }
    return json.dumps(d, separators=(",", ":")).encode()


def write_rtab_numpy(maker, np_cols) -> bytes:
    rows = len(next(iter(np_cols.values()))[1])
    cols_info = []
    chunks = []
    offset = 0
    for name in sorted(np_cols):
        kind, arr = np_cols[name]
        pad = align16(offset) - offset
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        raw = np.ascontiguousarray(arr, dtype=KIND_DTYPE[kind]).tobytes()
        cols_info.append({
            "name": name,
            "kind": kind,
            "offset": offset,
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
        chunks.append(raw)
        offset += len(raw)
    data = b"".join(chunks)
    hdr = {
        "schema": "rendom.table/2",
        "maker": maker,
        "rows": rows,
        "columns": cols_info,
        "data_sha256": hashlib.sha256(data).hexdigest(),
    }
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode()
    hdr_digest = hashlib.sha256(hdr_bytes).digest()
    pre = b"RNDMTABL" + struct.pack("<Q", len(hdr_bytes)) + hdr_digest + hdr_bytes
    pad = align16(len(pre)) - len(pre)
    return pre + (b"\x00" * pad) + data


def write_rtab_pure_stdlib(maker, list_cols) -> bytes:
    rows = len(next(iter(list_cols.values()))[1])
    cols_info = []
    chunks = []
    offset = 0
    for name in sorted(list_cols):
        kind, vals = list_cols[name]
        pad = align16(offset) - offset
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        if kind == "u32":
            a = array.array("I", vals)
        elif kind == "i32":
            a = array.array("i", vals)
        elif kind == "f32":
            a = array.array("f", vals)
        else:
            a = array.array("f", (x for row in vals for x in row))
        if sys.byteorder != "little":
            a.byteswap()
        raw = a.tobytes()
        cols_info.append({
            "name": name,
            "kind": kind,
            "offset": offset,
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
        chunks.append(raw)
        offset += len(raw)
    data = b"".join(chunks)
    hdr = {
        "schema": "rendom.table/2",
        "maker": maker,
        "rows": rows,
        "columns": cols_info,
        "data_sha256": hashlib.sha256(data).hexdigest(),
    }
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode()
    hdr_digest = hashlib.sha256(hdr_bytes).digest()
    pre = b"RNDMTABL" + struct.pack("<Q", len(hdr_bytes)) + hdr_digest + hdr_bytes
    pad = align16(len(pre)) - len(pre)
    return pre + (b"\x00" * pad) + data


def write_rtab_zstd(maker, np_cols) -> bytes:
    import zstandard as zstd
    rows = len(next(iter(np_cols.values()))[1])
    cols_info = []
    chunks = []
    offset = 0
    for name in sorted(np_cols):
        kind, arr = np_cols[name]
        pad = align16(offset) - offset
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        raw = np.ascontiguousarray(arr, dtype=KIND_DTYPE[kind]).tobytes()
        cols_info.append({
            "name": name,
            "kind": kind,
            "offset": offset,
            "sha256": hashlib.sha256(raw).hexdigest(),
        })
        chunks.append(raw)
        offset += len(raw)
    data = b"".join(chunks)
    comp = zstd.ZstdCompressor(level=3).compress(data)
    hdr = {
        "schema": "rendom.table/2+zstd",
        "maker": maker,
        "rows": rows,
        "columns": cols_info,
        "data_sha256": hashlib.sha256(data).hexdigest(),
    }
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode()
    hdr_digest = hashlib.sha256(hdr_bytes).digest()
    return b"RNDMTABZ" + struct.pack("<Q", len(hdr_bytes)) + hdr_digest + hdr_bytes + comp


def write_npz(maker, np_cols, compress: bool) -> bytes:
    buf = io.BytesIO()
    comp = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    kinds = {k: t for k, (t, _) in np_cols.items()}
    meta = json.dumps({"schema": "rendom.table/1", "maker": maker, "kinds": kinds}, separators=(",", ":")).encode()
    with zipfile.ZipFile(buf, "w", compression=comp) as zf:
        zf.writestr("meta.json", meta)
        for name in sorted(np_cols):
            kind, arr = np_cols[name]
            nb = io.BytesIO()
            np.save(nb, np.ascontiguousarray(arr, dtype=KIND_DTYPE[kind]), allow_pickle=False)
            zf.writestr(f"{name}.npy", nb.getvalue())
    return buf.getvalue()


def write_glb(maker, np_cols) -> bytes:
    rows = len(next(iter(np_cols.values()))[1])
    chunks = []
    offset = 0
    bvs = []
    accs = []
    kinds = {}
    for idx, name in enumerate(sorted(np_cols)):
        kind, arr = np_cols[name]
        kinds[name] = kind
        pad = align16(offset) - offset
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        raw = np.ascontiguousarray(arr, dtype=KIND_DTYPE[kind]).tobytes()
        bvs.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "name": name})
        accs.append({
            "bufferView": idx,
            "byteOffset": 0,
            "componentType": GLTF_COMP[kind],
            "count": rows,
            "type": GLTF_TYPE[kind],
            "name": name,
        })
        chunks.append(raw)
        offset += len(raw)
    bin_pad = (4 - (offset % 4)) % 4
    if bin_pad:
        chunks.append(b"\x00" * bin_pad)
        offset += bin_pad
    bin_bytes = b"".join(chunks)
    root = {
        "asset": {
            "version": "2.0",
            "generator": "rendom",
            "extras": {"schema": "rendom.table/1", "maker": maker, "kinds": kinds},
        },
        "buffers": [{"byteLength": len(bin_bytes)}],
        "bufferViews": bvs,
        "accessors": accs,
    }
    jbytes = json.dumps(root, separators=(",", ":")).encode()
    jpad = (4 - (len(jbytes) % 4)) % 4
    jbytes += b" " * jpad
    total = 12 + 8 + len(jbytes) + 8 + len(bin_bytes)
    return (
        b"glTF"
        + struct.pack("<II", 2, total)
        + struct.pack("<I", len(jbytes))
        + b"JSON"
        + jbytes
        + struct.pack("<I", len(bin_bytes))
        + b"BIN\x00"
        + bin_bytes
    )


def write_flatbuffers(maker, np_cols) -> bytes:
    import flatbuffers
    rows = len(next(iter(np_cols.values()))[1])
    raw_size = sum(arr.nbytes for _, arr in np_cols.values())
    b = flatbuffers.Builder(raw_size + 4096)
    col_offs = []
    for name in sorted(np_cols):
        kind, arr = np_cols[name]
        name_off = b.CreateString(name)
        raw = np.ascontiguousarray(arr, dtype=KIND_DTYPE[kind]).tobytes()
        data_off = b.CreateByteVector(raw)
        b.StartObject(3)
        b.PrependUOffsetTRelativeSlot(0, name_off, 0)
        b.PrependUint8Slot(1, KIND_ID[kind], 0)
        b.PrependUOffsetTRelativeSlot(2, data_off, 0)
        col_offs.append(b.EndObject())
    b.StartVector(4, len(col_offs), 4)
    for off in reversed(col_offs):
        b.PrependUOffsetTRelative(off)
    cols_vec = b.EndVector()
    schema_off = b.CreateString("rendom.table/1")
    maker_off = b.CreateString(json.dumps(maker, separators=(",", ":")))
    b.StartObject(4)
    b.PrependUOffsetTRelativeSlot(0, schema_off, 0)
    b.PrependUOffsetTRelativeSlot(1, maker_off, 0)
    b.PrependUint64Slot(2, rows, 0)
    b.PrependUOffsetTRelativeSlot(3, cols_vec, 0)
    root = b.EndObject()
    b.Finish(root, file_identifier=b"RTAB")
    return bytes(b.Output())


def bench_py_writers(tables, out_dir):
    writers = [
        ("json_kit", "json", lambda m, nc, lc: write_json_kit(m, nc)),
        ("rtab_numpy", "rtab", lambda m, nc, lc: write_rtab_numpy(m, nc)),
        ("rtab_stdlib_no_numpy", "rtab", lambda m, nc, lc: write_rtab_pure_stdlib(m, lc)),
        ("rtab_zstd", "rtabz", lambda m, nc, lc: write_rtab_zstd(m, nc)),
        ("npz_raw", "npz", lambda m, nc, lc: write_npz(m, nc, False)),
        ("npz_deflate", "npz", lambda m, nc, lc: write_npz(m, nc, True)),
        ("gltf_glb", "glb", lambda m, nc, lc: write_glb(m, nc)),
        ("flatbuffers", "fb", lambda m, nc, lc: write_flatbuffers(m, nc)),
    ]
    res = {}
    print("=== PYTHON WRITE BENCHMARKS (beat12: 15 tables, 76,051 pieces) ===")
    for name, ext, fn in writers:
        d = os.path.join(out_dir, f"py_{name}")
        os.makedirs(d, exist_ok=True)
        times = []
        total_bytes = 0
        for it in range(ITERS):
            t0 = time.perf_counter()
            tb = 0
            for tname, maker, nc, lc in tables:
                data = fn(maker, nc, lc)
                _h = hashlib.sha256(data).hexdigest()
                tb += len(data)
                with open(os.path.join(d, f"{tname}.{ext}"), "wb") as f:
                    f.write(data)
            times.append((time.perf_counter() - t0) * 1e3)
            total_bytes = tb
        med = statistics.median(times)
        print(f"{name:22s} size={total_bytes:9d} ({total_bytes/1e6:4.2f} MB) | py_write_median={med:7.2f} ms")
        res[name] = {"size_bytes": total_bytes, "write_py_ms": med, "all_ms": times}
    return res


def force_rmtree(path):
    if not os.path.exists(path):
        return
    def _onexc(func, p, exc):
        os.chmod(p, 0o700)
        func(p)
    shutil.rmtree(path, onexc=_onexc)


def bench_git_deltas(out_dir):
    samples_dir = os.path.join(out_dir, "git_samples")
    if not os.path.isdir(samples_dir):
        print("No git_samples dir yet; skipping git delta test.")
        return {}
    print("\n=== GIT DIFF & PACK DELTA (10-row edit on hills_rock, 24,225 pieces) ===")
    res = {}
    v0_files = sorted(f for f in os.listdir(samples_dir) if "_v0." in f)
    for f0 in v0_files:
        fmt, ext = f0.split("_v0.")
        f1 = f"{fmt}_v1.{ext}"
        p0 = os.path.join(samples_dir, f0)
        p1 = os.path.join(samples_dir, f1)
        if not os.path.exists(p1):
            continue
        repo = os.path.join(out_dir, f"_git_{fmt}")
        force_rmtree(repo)
        os.makedirs(repo)
        def git(*args):
            return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=True).stdout.strip()
        git("init", "-q")
        git("config", "user.email", "bench@local")
        git("config", "user.name", "bench")
        target = os.path.join(repo, f"hills_rock.{ext}")
        shutil.copyfile(p0, target)
        git("add", ".")
        git("commit", "-q", "-m", "v0")
        git("gc", "-q")
        pack0 = sum(os.path.getsize(os.path.join(repo, ".git/objects/pack", x)) for x in os.listdir(os.path.join(repo, ".git/objects/pack")) if x.endswith(".pack"))
        shutil.copyfile(p1, target)
        diff_stat = git("diff", "--stat")
        git("add", ".")
        git("commit", "-q", "-m", "v1")
        git("gc", "-q")
        pack1 = sum(os.path.getsize(os.path.join(repo, ".git/objects/pack", x)) for x in os.listdir(os.path.join(repo, ".git/objects/pack")) if x.endswith(".pack"))
        delta = pack1 - pack0
        sz = os.path.getsize(p0)
        print(f"{fmt:14s} file={sz:9d} | pack_v0={pack0:9d} | pack_delta={delta:9d} ({100.0*delta/max(1,pack0):5.1f}%) | diff: {diff_stat.splitlines()[0] if diff_stat else ''}")
        res[fmt] = {
            "file_bytes": sz,
            "pack_v0_bytes": pack0,
            "pack_v1_bytes": pack1,
            "pack_delta_bytes": delta,
            "diff_stat": diff_stat,
        }
        force_rmtree(repo)
    return res


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    tables = load_tables(BEAT_DIR)
    py_res = bench_py_writers(tables, OUT_DIR)
    git_res = bench_git_deltas(OUT_DIR)
    with open(os.path.join(OUT_DIR, "py_git_results.json"), "w") as f:
        json.dump({"python_write": py_res, "git_delta": git_res}, f, indent=2)
