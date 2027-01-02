# Luau gate dependency licences

The Rust inventory comes from Cargo metadata for `x86_64-pc-windows-msvc` and
`aarch64-apple-darwin`. The latter is a dependency inventory. Its linked run is
the Apple gate. The interpreter uses `mlua` 0.11.6 with only the `luau`
feature, `mlua-sys` 0.10.0, and `luau0-src` 0.18.3+luau709. The bundled
compiler and VM run in process.

## In the target

| Licence used | Rust packages and exact versions |
|---|---|
| MIT | `generic-array` 0.14.7, `libm` 0.2.16, `mlua` 0.11.6, `mlua-sys` 0.10.0, `zmij` 1.1.23 |
| MIT option | `block-buffer` 0.10.4, `bstr` 1.14.0, `bytemuck` 1.25.2, `cfg-if` 1.0.5, `cpufeatures` 0.2.17, `crypto-common` 0.1.7, `digest` 0.10.7, `either` 1.19.0, `itoa` 1.0.19, `libc` 0.2.192, `lock_api` 0.4.14, `memchr` 2.8.4, `num-traits` 0.2.19, `parking_lot` 0.12.5, `parking_lot_core` 0.9.12, `rustc-hash` 2.1.5, `scopeguard` 1.2.0, `serde` 1.0.230, `serde_core` 1.0.230, `serde_json` 1.0.157, `sha2` 0.10.9, `smallvec` 1.16.7, `typenum` 1.20.1 |
| MIT option, Windows | `windows-link` 0.2.1 |
| Repository MIT | `rendom-core` 0.1.0, `rendom-files` 0.1.0, `rendom-kit` 0.1.0, `rendom-layout` 0.1.0, `rendom-motion` 0.1.0, `rendom-scene` 0.1.0, `rendom-script` 0.1.0, `rendom-store` 0.1.0 |

The `luau0-src` crate's MIT licence covers the bundled Lua and Luau sources.
Its build lists these C++ archives for both targets:

| Archive | Source | Licence |
|---|---|---|
| `luauast` | `luau/Ast` | MIT |
| `luaucommon` | `luau/Common` | MIT |
| `luaucompiler` | `luau/Compiler` | MIT |
| `luauconfig` | `luau/Config` | MIT |
| `luaucustom` | `luau/Custom` | MIT |
| `luaurequire` | `luau/Require` | MIT |
| `luauvm` | `luau/VM`, including Lua-derived code | MIT |

The `luau-codegen` feature is disabled. MSVC supplies the Windows system
runtime. Apple uses the platform C++ runtime.

## Build tools

These packages execute during compilation and do not link into the target
program. They appear in Cargo metadata alongside the target dependencies.

| Licence | Rust packages and exact versions |
|---|---|
| MIT | `luau0-src` 0.18.3+luau709 |
| MIT option | `autocfg` 1.5.2, `bytemuck_derive` 1.12.1, `cc` 1.15.0, `find-msvc-tools` 0.1.18, `jobserver` 0.1.36, `pkg-config` 0.3.34, `proc-macro2` 1.0.107, `quote` 1.0.47, `rustversion` 1.0.23, `serde_derive` 1.0.230, `shlex` 2.0.1, `syn` 3.0.10, `version_check` 0.9.5 |
| MIT option, Windows | `getrandom` 0.4.4 |
| (MIT OR Apache-2.0) AND Unicode-3.0 | `unicode-ident` 1.0.27, used by the build-time proc macros |
