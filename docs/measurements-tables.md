# Table format measurements

Measured on 25 December 2026 on an Intel Core i9-12900K (16C / 24T), 63.7 GB RAM, Windows 11 10.0.26300, Rust 1.99.1, Python 3.12.7 (`numpy 2.4.4`, `flatbuffers 25.12.19`, `zstandard 0.25.0`; `pyarrow` and `usd-core` not installed). CPU-only, with light background load (a film render on GPU and 4 CPU threads).

**Dataset.** Read-only copy of `beat12` (`../art-engine-refs/beat12/`): 15 external table files, **76,051 pieces** (1–24,225 rows/table, 7–10 columns; raw 32-bit payload 5.01 MB; compact JSON 9.04 MB). All formats passed bit-for-bit round-trip checks across all 15 tables. Code: `probes/tables/` (throwaway); raw JSON: `../art-engine-refs/beat12-bench/`.

**Commands:** `cargo run --release --manifest-path probes/tables/Cargo.toml -j 4`, `python probes/tables/measure_py.py`, `python probes/tables/measure_compile.py`.

## CPU share of `rendom frame` (before `.rtab` and `read.rs` fixes)

| Step | Median, ms | Share of 3 s | Cause |
|---|---:|---:|---|
| `Scene::load_file` (old, warm) | **1,128.9** | **37.6 %** | Two bugs in old `rendom-scene/src/read.rs`: |
| — `TableFile::read` → `scan_json_lines` | 921.5 | 30.7 % | Scanned ~530k array elements up to depth 5 to locate `/schema` and `/maker/script` |
| — `to_value` + `from_value` round-trip | 99.3 | 3.3 % | Re-serialised parsed tables to `serde_json::Value` and back |
| — direct JSON (`fs::read` + SHA-256 + `serde_json` + `check_pieces`) | 40.9 | 1.4 % | 4.1 ms warm I/O (12.3 ms cold) + 6.1 ms SHA-256 + 26.5 ms parse + 1.4 ms check |
| `World::new` CPU prep (`Object::pieces` + `Table::pieces`) | 64.8 | 2.2 % | Clones tables, transforms to world, re-checks, packs 8.52 MB `PieceRest` |
| `state_at` (1 frame) | 0.004 | 0.0 % | Camera/track lookup |
| Remaining GPU/output steps (estimated, not measured) | ~1,800 | ~60 % | Vulkan init, shader/pipeline cache, GPU draw, readback, PNG encode/check |

## Format comparison on `beat12` (15 tables, 76,051 pieces)

Medians of 20 warm reads (after 3 warm-ups), 5 cold reads (`FILE_FLAG_NO_BUFFERING`), 10 Rust writes, 5 Python writes, and 10 read-modify-write edits on `hills_rock` (24,225 pieces). Zero-copy uses `memmap2` (`with SHA-256 / without SHA-256`). Clean `cargo build --release -j 4` baseline (`rendom-core/scene` + `memmap2`, 23 third-party crates): **20.3 s** (19.7–20.8 s).

| Format | Size, MB | Rust read warm / cold, ms | Zero-copy (SHA / no SHA), ms | Write Py / Rust, ms | Edit 1 col / 10 rows, ms | Git diff; 10-row pack delta | Licence (transitive) | +crates / clean build |
|---|---:|---:|---:|---:|---:|---|---|---|
| **JSON (old `load_file`)** | 9.04 | **1,128.9** / — | no | 362.6 / — | — | 1-line text (`2 +-`); 444 B | MIT / Apache-2.0 | +0 / 20.3 s |
| **JSON (direct `serde_json`)** | 9.04 | 40.9 / 48.2 | no | 362.6 / 43.4 | 25.3 / 27.3 | 1-line text (`2 +-`); 444 B | MIT / Apache-2.0 | +0 / 20.3 s |
| **Plain column (`.rtab`)** | **5.03** | **7.6** / **14.0** | **yes (6.9 / 0.95)** | **23.5** (*95.6*¹) / 21.5² | **4.7** / 8.3 | binary; **525 B** (0.1 %) | MIT / Apache-2.0 | **+0** (+3 mmap) / **20.3 s** |
| Plain column + zstd (`rtabz`) | 2.53 | 17.5 / 39.0 | no | 50.1 / 42.8 | 19.8 / 18.7 | binary; 70.9 KB (8.3 %) | +BSD-3 (`zstd`) | +9 / 26.5 s (+6 s) |
| **npy/npz (uncompressed)** | 5.04 | 13.1 / 18.2 | no³ | 22.5 / 21.7 | 8.9 / 8.8 | binary; 360 B (0.0 %) | MIT / Apache-2.0 / 0BSD | +36 / 30.8 s (+11 s) |
| npy/npz (deflate) | 2.45 | 28.9 / 31.7 | no | 232.3 / 107.0 | 44.6 / 56.4 | binary; 172.5 KB (20.7 %) | MIT / Apache-2.0 / 0BSD | +36 / 30.8 s (+11 s) |
| **Arrow IPC (Feather v2)** | 5.06 | 8.5 / 17.7 | yes (9.1 / 2.15) | *needs `pyarrow`*⁴ / 14.9 | 7.6 / 7.0 | binary; 345 B (0.0 %) | Apache-2.0 / MIT / BSD-2 | +28 / 91.5 s (+71 s) |
| **Parquet (zstd / snappy)** | 3.44 / 3.81 | 18.3 / 24.1 (13.9 / 20.6) | no | *needs `pyarrow`*⁴ / 72.1 (38.8) | 16.7 / 17.7 | binary; 296 KB (27 %) / 90 KB (9 %) | Apache-2.0 / MIT / BSD | +41 / 156.5 s (+136 s) |
| **glTF 2.0 accessors (`.glb`)** | 5.04 | 7.1 / 13.4 | yes (6.5 / 0.99) | 17.0 / 11.8 | 5.4 / 5.3 | binary; 342 B (0.0 %) | MIT OR Apache-2.0 | +7 / 42.6 s (+22 s) |
| **FlatBuffers (`.fb`)** | 5.02 | 6.7 / 12.3 | yes⁵ (6.4 / 0.81) | 18.3 / 11.3 | 5.0 / 4.8 | binary; 360 B (0.0 %) | Apache-2.0 / MIT | +4 / 22.0 s (+2 s) |
| **OpenUSD Crate (`.usdc`)** | 4.10 | 7.9 / 12.4 | no⁶ | *needs `usd-core`*⁴ / 15.4 | 6.2 / 6.1 | binary; 330 B (0.0 %) | MIT (`openusd`)⁷ | +50 / 158.3 s (+138 s) |

¹ Stdlib Python (`array.array`, zero packages): 95.6 ms; `numpy.tobytes()`: 23.5 ms; bit-identical.
² Prototype hashed the 5 MB payload three times; single-pass hashing matches `.glb`/`.fb` (~12 ms).
³ `np.savez` ZIP entries are not 4/16-byte aligned; loose `.npy` files per column multiply file count 7–10×.
⁴ PyPI wheel sizes (not installed): `pyarrow` ~35–120 MB, `usd-core` ~13.5–14 MB.
⁵ FlatBuffers `ubyte` vectors are 1-byte aligned unless forced with padding/structs.
⁶ `openusd 0.9.0` mmaps but allocates `Vec` on decode and compresses integer arrays by default.
⁷ Measured with pure-Rust `openusd 0.9.0` (MIT). Official C++ OpenUSD is Tomorrow Open Source Technology License 1.0 (Apache-2.0 with trademark clause).

## Decision: plain column file (`.rtab`, schema `rendom.table/2`)

Scene files stay JSON; external piece/point tables use `.rtab` (8 B magic `RNDMTABL`, `u64` LE header length, 32 B header SHA-256, JSON header with `schema`/`maker`/`rows`/`columns`, zero-padded to 16 B, then 16-byte-aligned LE column arrays). Legacy `.json` tables stay readable, with `read.rs` fixed (`scan_json_lines` only on error; no `serde_json::Value` round-trip: 1,129 → ~41 ms).

**Why `.rtab`:** 7.6 ms warm (148× faster than old `load_file`, 5.4× faster than fixed JSON), 0.95–6.9 ms mmap, 23.5 ms Python write (15× faster than JSON), 0 new crates (+3 with `memmap2`), 0 s build tax, ~80-line stdlib Python writer.

**Why not the others:**
- **glTF `.glb`:** no signed `I32` accessor type (ticks like `arrive`/`birth` require `U32` smuggling + `extras`), +22 s clean build.
- **FlatBuffers:** needs `flatbuffers` Python package, no built-in SHA-256 framing, needs schema codegen or `unsafe` vtables.
- **Arrow IPC / Parquet / OpenUSD:** +28 to +50 crates, +71 to +138 s clean build, heavy Python wheels.
- **Compressed (`rtabz` / `parquet` / `npz_deflate`):** saves ~2.5 MB on disk but kills zero-copy mmap, slows reads 2.3–3.8×, breaks stdlib Python writing, and destroys Git pack deltas (71–296 KB per 10-row edit vs 525 B; Git already zlib-packs `.rtab` to 819 KB vs 890 KB for JSON).

**Trade-offs & limits:** Binary diffs need `rendom table` or git `textconv`; uncompressed footprint (~66 B/piece); external tools (DuckDB, Blender, Houdini) need `rendom table convert`. Does not address the ~1.8 s per-process `rendom frame` GPU/startup cost (amortised by `rendom render`) or the 65 ms `World::new` pack step.

**What would change it:**
1. Beats routinely exceed ~10M pieces (>650 MB uncompressed) so I/O dominates → add per-column LZ4/Zstd or Arrow IPC + LZ4.
2. External DCCs or data tools must read/write tables natively → Arrow IPC (data tools) or glTF/OpenUSD (DCCs).
3. Tables need variable-length strings, nested structs, or per-piece nulls → Arrow IPC.
