# Table format measurements

Measured on 25 December 2026 on a 12th Gen Intel Core i9-12900K (16C / 24T), 63.7 GB RAM, Windows 11 10.0.26300, Rust 1.99.1, Python 3.12.7 (`numpy 2.4.4`, `flatbuffers 25.12.19`, `zstandard 0.25.0`; `pyarrow` and `usd-core` not installed). CPU-only; a film render ran concurrently on the GPU and 4 CPU threads, so wall/compile times include light background load.

**Dataset.** A read-only copy of `beat12` at `C:/Developer/art-engine-refs/beat12/`: 15 external table files, **76,051 pieces** total (1 to 24,225 rows per table; 7–10 columns; raw 32-bit packed payload = 5.01 MB; compact JSON = 9.04 MB). Every format passed a bit-for-bit round-trip check across all 15 tables. Code: `probes/tables/` (throwaway, never imported by the engine); raw outputs: `C:/Developer/art-engine-refs/beat12-bench/*.json`.

**Commands:**
- `cargo run --release --manifest-path probes/tables/Cargo.toml -j 4` (scene breakdown + Rust read/write/edit)
- `python probes/tables/measure_py.py` (Python writes + Git diff and packfile delta)
- `python probes/tables/measure_compile.py` (net new crates, licences, clean release compile at `-j 4`)

## Share of the 3 s of `rendom frame`

`crates/rendom-cli/src/still.rs` prints one stderr line per crate (`scene`, `core`, `gpu`, `shader`, `motion`, `graph`, `render`, `image`, `output`, `check`, `cli`) with elapsed time only for `graph` (`gpu_ms`) and `cli` (`wall_ms`), not per step. We timed the CPU steps directly on the `beat12` copy (GPU untouched):

| Step in `rendom frame` | Median, ms | Share of 3 s | Cause (verified in source) |
|---|---:|---:|---|
| `Scene::load_file` (today, warm) | **1,128.9** | **37.6 %** | Dominated by two bugs in `rendom-scene/src/read.rs` |
| — `TableFile::read` -> `scan_json_lines` | 921.5 | 30.7 % | `read.rs:65` scans every array element up to depth 5 (~530k `BTreeMap<String, u32>` keys) just to find `/schema` and `/maker/script` |
| — `to_value` + `from_value` round-trip | 99.3 | 3.3 % | `read.rs:276–299` re-serialises parsed tables to `serde_json::Value` and deserialises back |
| — real JSON cost (`fs::read` + SHA-256 + `serde_json` + `check_pieces`) | 40.9 | 1.4 % | 4.1 ms warm I/O (12.3 ms cold) + 6.1 ms SHA-256 + 26.5 ms parse + 1.4 ms `check_pieces` |
| `World::new` CPU prep (`Object::pieces` + `Table::pieces`) | 64.8 | 2.2 % | Clones tables, transforms to world, re-runs `check_pieces`, packs 8.52 MB `PieceRest` |
| `state_at` (1 frame) | 0.004 | 0.0 % | Pure camera/track lookup |
| Remaining GPU/output steps (estimated, not measured) | ~1,800 (est.) | ~60 % (est.) | Remainder of 3 s: Vulkan init, shader/pipeline cache, GPU draw, readback, PNG encode/check |

## Format comparison on `beat12` (15 tables, 76,051 pieces)

Medians of 20 warm reads (after 3 warm-ups), 5 cold reads (Windows `FILE_FLAG_NO_BUFFERING`, bypassing the OS page cache), 10 Rust writes, 5 Python writes, and 10 read-modify-write edits on the largest table (`hills_rock`, 24,225 pieces). Zero-copy (`ZC`) maps the file with `memmap2` and borrows typed slices directly (`with SHA-256 / without SHA-256`). Compile times are clean `cargo build --release -j 4` overriding `build.build-dir`; baseline (`rendom-core/scene` + `memmap2`, 23 third-party crates) compiled in 19.7–20.8 s (median **20.3 s**).

| Format | Size, MB | Rust read warm / cold, ms | Zero-copy (SHA / no SHA), ms | Write Py / Rust, ms | Edit 1 col / 10 rows, ms | Git diff; 10-row pack delta | Licence (transitive) | Weight: +crates / clean build |
|---|---:|---:|---:|---:|---:|---|---|---|
| **JSON (today `load_file`)** | 9.04 | **1,128.9** / — | no | 362.6 / — | — | 1-line text (`2 +-`); 444 B | MIT / Apache-2.0 | +0 / 20.3 s |
| **JSON (direct `serde_json`)** | 9.04 | 40.9 / 48.2 | no | 362.6 / 43.4 | 25.3 / 27.3 | 1-line text (`2 +-`); 444 B | MIT / Apache-2.0 | +0 / 20.3 s |
| **Plain column (`rtab`)** | **5.03** | **7.6** / **14.0** | **yes (6.9 / 0.95)** | **23.5** (*95.6*¹) / 21.5² | **4.7** / 8.3 | binary; **525 B** (0.1 %) | MIT / Apache-2.0 | **+0** (+3 mmap) / **20.3 s** |
| Plain column + zstd (`rtabz`) | 2.53 | 17.5 / 39.0 | no | 50.1 / 42.8 | 19.8 / 18.7 | binary; 70.9 KB (8.3 %) | +BSD-3 (`zstd`) | +9 / 26.5 s (+6 s) |
| **npy/npz (uncompressed)** | 5.04 | 13.1 / 18.2 | no³ | 22.5 / 21.7 | 8.9 / 8.8 | binary; 360 B (0.0 %) | MIT / Apache-2.0 / 0BSD | +36 / 30.8 s (+11 s) |
| npy/npz (deflate) | 2.45 | 28.9 / 31.7 | no | 232.3 / 107.0 | 44.6 / 56.4 | binary; 172.5 KB (20.7 %) | MIT / Apache-2.0 / 0BSD | +36 / 30.8 s (+11 s) |
| **Arrow IPC (Feather v2)** | 5.06 | 8.5 / 17.7 | yes (9.1 / 2.15) | *needs `pyarrow`*⁴ / 14.9 | 7.6 / 7.0 | binary; 345 B (0.0 %) | Apache-2.0 / MIT / BSD-2 | +28 / 91.5 s (+71 s) |
| **Parquet (zstd / snappy)** | 3.44 / 3.81 | 18.3 / 24.1 (13.9 / 20.6) | no | *needs `pyarrow`*⁴ / 72.1 (38.8) | 16.7 / 17.7 | binary; 296 KB (27 %) / 90 KB (9 %) | Apache-2.0 / MIT / BSD | +41 / 156.5 s (+136 s) |
| **glTF 2.0 accessors (`.glb`)** | 5.04 | 7.1 / 13.4 | yes (6.5 / 0.99) | 17.0 / 11.8 | 5.4 / 5.3 | binary; 342 B (0.0 %) | MIT OR Apache-2.0 | +7 / 42.6 s (+22 s) |
| **FlatBuffers (`.fb`)** | 5.02 | 6.7 / 12.3 | yes⁵ (6.4 / 0.81) | 18.3 / 11.3 | 5.0 / 4.8 | binary; 360 B (0.0 %) | Apache-2.0 / MIT | +4 / 22.0 s (+2 s) |
| **OpenUSD Crate (`.usdc`)** | 4.10 | 7.9 / 12.4 | no⁶ | *needs `usd-core`*⁴ / 15.4 | 6.2 / 6.1 | binary; 330 B (0.0 %) | MIT (`openusd`)⁷ | +50 / 158.3 s (+138 s) |

¹ Pure Python stdlib (`array.array`, zero installed packages, no numpy): 95.6 ms; with numpy `.tobytes()`: 23.5 ms. Both emit bit-identical bytes.
² Prototype hashed the 5 MB payload three times (per-column + data blob + file digest); hashing once per column/file matches `glb`/`flatbuffers` (~12 ms).
³ Standard `np.savez` ZIP entries are not 4/16-byte aligned; loose `.npy` files per column would be zero-copy but multiply file count 7–10×.
⁴ Sourced from PyPI (not installed locally): `pyarrow` wheel is ~35–120 MB; `usd-core` Windows wheel is ~13.5–14 MB (C++ binaries).
⁵ FlatBuffers `ubyte` vectors are 1-byte aligned unless forced; safe zero-copy typed slices need explicit padding/alignment or generated structs.
⁶ `openusd` 0.9.0 mmaps the file but allocates `Vec` on attribute decode (`AbstractData::field`); Crate also compresses integer arrays by default.
⁷ Measured with pure-Rust `openusd 0.9.0` (MIT). Official C++ OpenUSD is Tomorrow Open Source Technology License 1.0 (Apache-2.0 with trademark clause).

## Recommendation: plain column file (`.rtab`, schema `rendom.table/2`)

**Keep the short scene JSON; store external piece/point tables in `.rtab` (twin of `rendom-cache`).** Layout: `8 B` magic (`RNDMTABL`), `u64` LE header length, `32 B` header SHA-256, JSON header (`schema`, `maker`, `rows`, `columns: [{name, kind, offset, sha256}]`), zero-padded to 16 B, followed by 16-byte-aligned little-endian column arrays. Old `.json` tables stay readable, and we also fix `read.rs` (`scan_json_lines` only on error; no `serde_json::Value` round-trip) so legacy JSON drops from 1,129 ms to ~41 ms.

**Why `.rtab` over the runners-up:**
- **Speed & simplicity:** 7.6 ms warm to a validated `Table` (**148× faster than today**, **5.4× faster than fixed JSON**), 0.95–6.9 ms zero-copy mmap, 23.5 ms Python write (15× faster than JSON), **0 new crates** (+3 if `memmap2` is added), **0 s compile tax**, and **one ~80-line stdlib Python writer with zero installed packages**.
- **Why not glTF `.glb` or FlatBuffers (within 1 ms on speed):** glTF 2.0 has **no signed `I32` accessor type** (ticks like `arrive`/`birth` must be smuggled in `U32` + custom `extras`) and adds +22 s compile time. FlatBuffers needs a Python package (`flatbuffers`), lacks built-in SHA-256 framing, and requires schema codegen or `unsafe` manual vtables.
- **Why not Arrow IPC, Parquet, or OpenUSD `.usdc`:** +28 to +50 crates and **+71 to +138 s** clean release compile time for a 6-type numeric table, plus heavy Python wheels (`pyarrow` / `usd-core`).
- **Why not compressed (`rtabz` / `parquet` / `npz_deflate`):** Compression saves ~2.5 MB on disk, but kills zero-copy `mmap`, makes reads 2.3–3.8× slower, breaks zero-package Python writing, and **destroys Git pack deltas** (71–296 KB per 10-row edit vs 525 B uncompressed; Git already zlib-packs `.rtab` to 819 KB vs 890 KB for JSON).

**What it costs:** ~400 lines of Rust reader/writer/validation in `rendom-scene` + one ~80-line Python writer + `rendom table show|filter|set|convert` in `rendom-cli`; binary files need `rendom table` (or git `textconv`) to inspect diffs; uncompressed disk footprint is 5.03 MB (~66 B/piece) rather than ~2.5 MB compressed; external tools (DuckDB, Blender, Houdini) cannot open `.rtab` directly without `rendom table convert`.

**What it does not solve:** The remaining ~1.8 s of `rendom frame` (Vulkan startup, shader/pipeline load, GPU draw, PNG encode — use `rendom render` to amortise startup across frames); the 65 ms `World::new` CPU transform/pack step (`Object::pieces` + `Table::pieces`); raw human-readable `git diff` on table files.

**What would refute this recommendation:**
1. Beats routinely exceed ~10M pieces (>650 MB uncompressed) so disk or mesh transfer dominates load time -> add optional per-column LZ4/Zstd or switch to Arrow IPC with LZ4.
2. External DCCs or data tools (Houdini, Blender, DuckDB) must read/write RENDOM tables natively without conversion -> choose Arrow IPC (data tools) or glTF/OpenUSD (DCCs).
3. Tables gain variable-length strings, nested structs, or nulls per piece -> choose Arrow IPC.
4. After Phase 3 is built, `beat12` fails to load at least 10× faster than today (<113 ms) or produces any frame that differs by even 1 bit from JSON.
