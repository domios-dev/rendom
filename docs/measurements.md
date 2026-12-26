# GPU measurements

Measured on 24 December 2026 on the RTX 4090 of the workstation (driver 617.42, Windows 11, Vulkan 1.4.351), by Tesla. The code is in `probes/`: throwaway, never imported by the engine. Raw results: `probes/results/*.json`. The tables below are written from those files by `probes/tables.py`.

## Decisions

| # | Question | Decision | Evidence in one line |
|---|---|---|---|
| 1 | wgpu or raw Vulkan | **raw Vulkan (`ash`)** | On the card both are equally fast. But wgpu takes instances only from the processor: at 100,000 boxes and 8 time samples the frame takes 136 ms instead of 14 ms |
| 2 | Pieces in the structure | **instances of a unit box, top level rebuilt with fast build for every time sample** | 0.27 ms per build at 100,000 boxes; one mesh costs 1.14 ms and three times the memory |
| 3 | Ray query or pipeline | **ray query in compute** | 0 to 7 % apart, less than the noise: chosen because it is simpler, not because it is faster. Reordering made this scene 6 to 49 % slower |
| 4 | The field | **marched in the shader, compared by distance** | No clear difference at 3,000 boxes. At 100,000 the structure traces 12 to 15 % slower |
| 5 | Slang or GLSL | **Slang** | Same pixels, better messages. A one-line change takes 2.0 s (GLSL 2.2 s), over 95 % of it in the driver |
| 6 | Timestamps | **yes, one per pass, always on** | The parts add up to the whole within 1 % |
| 7 | Gentle mode | **submissions of about 16 ms, low priority, no pauses** | Cutting costs nothing measurable. It also did not shorten the wait of a tiny second process: at most 8 ms in every setting, even beside one uncut submission of 150 ms |
| 8 | Same picture | **promise bit-identical frames, for one shader binary, driver and card** | All five cases identical, for both sizes |
| 9a | Up to a million pieces | **allowed; landed pieces go into a second top level structure** | A million rebuilt: 1.75 ms per time sample. With 90 % landed: 0.27 ms |
| 9b, c | Dust | **splats against the depth of each time sample, summed in whole numbers** | 2 million points cost 1.2 ms per frame of 8 samples as splats, 31 ms in the ray structure, and those are twice as noisy. Splats are missing in reflections |

## How it was measured

**The scene is the same everywhere.** 1080x1920. 3,000 boxes (S, one tower) or 100,000 boxes (L, 34 towers), each with its own place, turn and size, flying in and stopping dead, moved on the graphics card as a pure function of film time for every time sample. A raymarched rock (five octaves of noise, up to 160 steps) in the same frame. A water plane. One shadow ray per camera hit, one reflection ray per water hit; each of these rays asks both the boxes and the rock. A frame with 8 time samples moves the boxes 8 times, builds the structure 8 times and traces 8 full pictures with one ray per pixel.

| 3,000 boxes | 100,000 boxes |
|---|---|
| ![S](../probes/results/still_S.png) | ![L](../probes/results/still_L.png) |

Hiding is right in both directions: stones fly in front of and behind the rock, the feet of the towers are cut by it, both show up in the water and shadow each other.

**Numbers.** `a / b` is median / 95th percentile. 60 repeats after warm-up; 20 for questions 5 and 7. GPU time comes from timestamps, wall time from the processor's clock around recording, submitting and waiting. Variants take turns frame by frame (A B C A B C), so that the desktop disturbs all of them alike.

**The desktop was in use.** Ordinary desktop programs ran all the time and took about 10 % of the card at full clock. One turn of the desktop costs a frame up to about 5 ms, which is why the 95th percentile of the shortest frames is 2 to 3 times their median. While Blender renders of the film team used the card, the runner waited; series they had touched were thrown away and repeated (`probes/results/log.txt`). Where a difference is smaller than this noise, the text says so.

**The clock is a trap.** This card needs about 6 s of steady work to climb from 1.3 to 2.7 GHz, and falls back when the work has gaps. The same variant costs 8.3 ms in one series and 15.1 ms in another, only because wgpu's work on the processor leaves gaps in the second. So:
- compare numbers only within one table and one time-sample count, never between tables;
- every probe warms up for 7 s;
- for the engine: short bursts of work run at about half speed. Keep the card fed.

**Validation.** All Vulkan probes ran with the Khronos validation layer 1.4.370, synchronisation checks included, without a message (`--validate`; exit code 3 if there is one). That the layer really listens was checked with `probes fault`, which makes one deliberate mistake and must fail. The final timings ran without the layer.

**Tools.** Slang 2026.24.2 and the LunarG SDK 1.4.370.0 are unpacked in `../art-engine-refs/tools`, without admin rights. The layer is found through an environment variable of the probe's own process; nothing was registered for other programs. The SDK's installer did leave one entry in the current user's list of installed apps. CMake was not needed.

### Commands

From the repository root, `P = cargo run --release --manifest-path probes/Cargo.toml --`:

| Question | Command |
|---|---|
| 1 | `P api --boxes 100000 --time-samples 8 --json` |
| 2 | `P accel --boxes 3000 --time-samples 8 --json` |
| 3 | `P pipeline --boxes 100000 --time-samples 8 --json` |
| 4 | `P field --boxes 3000 --time-samples 8 --json` |
| 5 | `P compile --json` |
| 6 | `P timing --boxes 100000 --time-samples 16 --json` |
| 7 | `P gentle --boxes 100000 --time-samples 100 --json` |
| 8 | `P same --boxes 3000 --json` |
| 9a | `P pieces --json` |
| 9b, 9c | `P dust --boxes 100000 --time-samples 8 --json` |
| stills | `P still --boxes 3000 --out s.png` |
| everything | `python probes/run_all.py`, then `python probes/tables.py` |

`ART_TOOLS` points to another tools folder if needed.

## 1. wgpu or raw Vulkan

What the engine needs, checked in the source of wgpu 31.0.1 and ash 0.38:

| Need | ash (raw Vulkan) | wgpu 31 |
|---|---|---|
| Ray queries | yes | yes, marked experimental, behind an `unsafe` token |
| Procedural shapes | yes | yes (`BlasGeometries::AabbGeometries`) |
| Ray tracing pipeline | yes | yes, experimental |
| **Instances written by the card** | yes | **no**: `Tlas` takes a list from the processor (`wgpu/src/api/tlas.rs`) |
| Rebuild in the frame | yes | yes, with a new scratch buffer for every build |
| **Refit** | yes | **no**: "only rebuild is implemented" (`wgpu-core/src/command/ray_tracing.rs:410`) |
| Timestamps per pass | yes | yes |
| Pipeline cache on disk | yes | yes on Vulkan (`PIPELINE_CACHE`) |
| Length of a submission | free | free |
| **Queue choice and priority** | yes | **no** in the public interface: queue family 0, priority 1.0 (`wgpu-hal/src/vulkan/adapter.rs:3348`); possible only through a callback one level down |
| Several queues | yes | no, one queue |
| Shaders | any SPIR-V | WGSL, or SPIR-V unchecked (`PASSTHROUGH_SHADERS`). Slang cannot write ray queries to WGSL (error E36107), so with Slang only the unchecked way remains |

"inst (CPU)" computes the 100,000 transforms on one processor thread and hands them to wgpu, because there is no other way in. "wgsl" is the same Slang shader written out as WGSL with the ray query filled in by hand.

<!-- api -->
| Boxes | Time samples | Variant | Build, ms per sample | Trace, ms per sample | Frame on the GPU, ms | Frame wall, ms | CPU recording, ms |
|---|---|---|---|---|---|---|---|
| 3,000 | 1 | ash inst (GPU) | 0.198 / 0.232 | 1.841 / 5.569 | 2.08 / 5.79 | 2.38 / 6.08 | 0.06 / 0.09 |
| 3,000 | 1 | ash mesh | 0.438 / 1.236 | 1.553 / 3.154 | 2.31 / 5.62 | 2.64 / 6.35 | 0.07 / 0.12 |
| 3,000 | 1 | wgpu inst (cpu) spirv | 0.285 / 0.316 | 1.780 / 4.184 | 2.12 / 4.51 | 2.93 / 7.07 | 0.51 / 0.65 |
| 3,000 | 1 | wgpu mesh spirv | 0.431 / 1.721 | 1.845 / 3.270 | 2.38 / 6.07 | 2.87 / 8.05 | 0.13 / 0.22 |
| 3,000 | 1 | wgpu mesh wgslchecked | 0.675 / 1.199 | 2.111 / 6.030 | 3.21 / 6.68 | 3.79 / 7.27 | 0.14 / 0.22 |
| 3,000 | 1 | wgpu mesh wgslunchecked | 0.436 / 1.140 | 1.510 / 3.472 | 2.22 / 7.90 | 2.68 / 9.04 | 0.14 / 0.23 |
| 3,000 | 1 | wgpu inst (cpu) wgslchecked | 0.286 / 0.316 | 1.965 / 6.113 | 2.28 / 6.47 | 3.24 / 7.34 | 0.51 / 0.70 |
| 3,000 | 8 | ash inst (GPU) | 0.210 / 0.253 | 1.673 / 2.244 | 15.13 / 19.75 | 15.72 / 20.12 | 0.10 / 0.20 |
| 3,000 | 8 | ash mesh | 0.428 / 0.886 | 1.648 / 2.305 | 17.16 / 21.95 | 18.03 / 23.24 | 0.14 / 0.23 |
| 3,000 | 8 | wgpu inst (cpu) spirv | 0.226 / 0.270 | 1.652 / 2.286 | 15.19 / 20.32 | 19.02 / 23.98 | 3.21 / 3.95 |
| 3,000 | 8 | wgpu mesh spirv | 0.430 / 0.936 | 1.673 / 2.289 | 17.81 / 21.85 | 20.95 / 22.78 | 0.49 / 0.69 |
| 3,000 | 8 | wgpu mesh wgslchecked | 0.431 / 0.876 | 1.826 / 2.367 | 18.28 / 22.57 | 19.68 / 23.53 | 0.47 / 0.77 |
| 3,000 | 8 | wgpu mesh wgslunchecked | 0.429 / 0.958 | 1.729 / 2.327 | 17.92 / 22.22 | 21.79 / 23.29 | 0.48 / 0.91 |
| 3,000 | 8 | wgpu inst (cpu) wgslchecked | 0.227 / 0.261 | 1.786 / 2.361 | 16.22 / 20.81 | 20.08 / 24.52 | 3.15 / 3.53 |
| 3,000 | 16 | ash inst (GPU) | 0.210 / 0.437 | 1.854 / 1.977 | 33.23 / 35.29 | 33.66 / 35.82 | 0.16 / 0.32 |
| 3,000 | 16 | ash mesh | 0.426 / 0.663 | 1.833 / 1.932 | 36.61 / 38.05 | 37.11 / 38.69 | 0.23 / 0.45 |
| 3,000 | 16 | wgpu inst (cpu) spirv | 0.221 / 0.449 | 1.860 / 1.971 | 33.58 / 35.32 | 40.43 / 44.18 | 6.38 / 8.04 |
| 3,000 | 16 | wgpu mesh spirv | 0.428 / 0.681 | 1.851 / 1.961 | 36.94 / 38.99 | 38.35 / 40.96 | 0.89 / 1.76 |
| 3,000 | 16 | wgpu mesh wgslchecked | 0.433 / 0.682 | 1.983 / 2.059 | 39.26 / 40.98 | 40.80 / 42.85 | 0.98 / 1.66 |
| 3,000 | 16 | wgpu mesh wgslunchecked | 0.445 / 0.663 | 1.926 / 2.065 | 38.26 / 40.66 | 39.68 / 42.36 | 1.01 / 1.58 |
| 3,000 | 16 | wgpu inst (cpu) wgslchecked | 0.221 / 0.463 | 1.976 / 2.064 | 35.48 / 37.22 | 42.51 / 44.54 | 6.46 / 8.01 |
| 100,000 | 1 | ash inst (GPU) | 0.348 / 0.430 | 0.921 / 1.224 | 1.35 / 1.86 | 1.61 / 2.35 | 0.05 / 0.06 |
| 100,000 | 1 | ash mesh | 1.566 / 1.908 | 0.941 / 1.299 | 2.63 / 3.55 | 2.89 / 3.82 | 0.05 / 0.08 |
| 100,000 | 1 | wgpu inst (cpu) spirv | 0.441 / 0.518 | 0.917 / 1.222 | 1.47 / 1.86 | 16.74 / 19.28 | 14.87 / 15.56 |
| 100,000 | 1 | wgpu mesh spirv | 1.556 / 1.917 | 0.959 / 1.292 | 2.66 / 3.33 | 3.03 / 3.74 | 0.12 / 0.15 |
| 100,000 | 1 | wgpu mesh wgslchecked | 1.556 / 5.164 | 0.994 / 1.529 | 2.70 / 8.45 | 3.02 / 8.80 | 0.11 / 0.17 |
| 100,000 | 1 | wgpu mesh wgslunchecked | 1.567 / 1.903 | 0.990 / 1.832 | 2.67 / 3.73 | 3.02 / 4.10 | 0.11 / 0.13 |
| 100,000 | 1 | wgpu inst (cpu) wgslchecked | 0.437 / 0.897 | 0.963 / 5.150 | 1.53 / 6.38 | 16.80 / 21.76 | 14.93 / 15.59 |
| 100,000 | 8 | ash inst (GPU) | 0.409 / 0.964 | 1.106 / 2.067 | 13.30 / 20.64 | 14.04 / 21.00 | 0.12 / 0.25 |
| 100,000 | 8 | ash mesh | 2.070 / 2.768 | 1.132 / 1.752 | 27.50 / 33.74 | 28.01 / 34.15 | 0.16 / 0.28 |
| 100,000 | 8 | wgpu inst (cpu) spirv | 0.422 / 1.019 | 1.117 / 1.705 | 13.45 / 19.94 | 136.25 / 148.28 | 120.59 / 133.23 |
| 100,000 | 8 | wgpu mesh spirv | 1.902 / 2.575 | 1.175 / 2.152 | 27.24 / 34.47 | 31.26 / 38.37 | 0.80 / 1.19 |
| 100,000 | 8 | wgpu mesh wgslchecked | 2.051 / 2.636 | 1.299 / 1.837 | 27.97 / 32.67 | 31.63 / 36.10 | 0.78 / 1.09 |
| 100,000 | 8 | wgpu mesh wgslunchecked | 1.856 / 2.631 | 1.179 / 1.775 | 26.98 / 32.73 | 31.02 / 36.40 | 0.80 / 1.04 |
| 100,000 | 8 | wgpu inst (cpu) wgslchecked | 0.429 / 0.588 | 1.168 / 1.971 | 13.69 / 20.79 | 134.99 / 151.05 | 121.08 / 136.16 |
| 100,000 | 16 | ash inst (GPU) | 0.404 / 0.692 | 1.266 / 1.604 | 28.05 / 33.40 | 29.38 / 34.87 | 0.16 / 0.22 |
| 100,000 | 16 | ash mesh | 2.035 / 2.569 | 1.294 / 1.666 | 55.18 / 63.64 | 56.09 / 64.15 | 0.22 / 0.30 |
| 100,000 | 16 | wgpu inst (cpu) spirv | 0.444 / 0.746 | 1.304 / 1.602 | 30.48 / 35.18 | 295.16 / 312.41 | 250.41 / 263.07 |
| 100,000 | 16 | wgpu mesh spirv | 2.157 / 2.547 | 1.343 / 1.867 | 58.19 / 64.37 | 64.66 / 69.49 | 1.29 / 2.00 |
| 100,000 | 16 | wgpu mesh wgslchecked | 2.064 / 2.620 | 1.381 / 1.876 | 59.12 / 70.19 | 63.38 / 76.62 | 1.34 / 2.39 |
| 100,000 | 16 | wgpu mesh wgslunchecked | 2.113 / 2.476 | 1.316 / 1.802 | 57.65 / 68.62 | 62.84 / 73.97 | 1.32 / 2.56 |
| 100,000 | 16 | wgpu inst (cpu) wgslchecked | 0.437 / 0.667 | 1.357 / 1.714 | 29.95 / 36.24 | 295.33 / 305.81 | 248.68 / 257.08 |
<!-- /api -->

The pictures against ash with the same way of building:

<!-- pictures -->
| Boxes | wgpu variant | Pixels that differ from ash | by more than 1/255 | Largest difference |
|---|---|---|---|---|
| 3,000 | wgpu inst (cpu) spirv | 208,972 | 130 | 0.137 |
| 3,000 | wgpu mesh spirv | 0 | 0 | 0.000 |
| 3,000 | wgpu mesh wgslchecked | 1,062,551 | 65 | 0.130 |
| 3,000 | wgpu mesh wgslunchecked | 1,062,551 | 65 | 0.130 |
| 3,000 | wgpu inst (cpu) wgslchecked | 1,216,781 | 160 | 0.137 |
| 100,000 | wgpu inst (cpu) spirv | 1,512,993 | 3,088 | 0.225 |
| 100,000 | wgpu mesh spirv | 0 | 0 | 0.000 |
| 100,000 | wgpu mesh wgslchecked | 192,030 | 21 | 0.115 |
| 100,000 | wgpu mesh wgslunchecked | 192,030 | 21 | 0.115 |
| 100,000 | wgpu inst (cpu) wgslchecked | 1,647,858 | 3,100 | 0.225 |
<!-- /pictures -->

**Decision: raw Vulkan through `ash`.** Speed on the card is no argument: the same SPIR-V gives the same pixels and, within the noise, the same times. WGSL with wgpu's safety checks traces 3 to 14 % slower. The features decide. Pieces are moved on the card, and wgpu cannot build a top level structure from a buffer the card wrote. The two ways around it:
- transforms computed on the processor: 100,000 boxes cost about 16 ms per time sample there (one thread in this probe; computing the transforms and wgpu's own share were not separated);
- one mesh for all boxes: the build costs 4 to 5 times as much as the instances, and pieces that have landed cannot be kept apart cheaply.

Refit, a second queue and queue priority are missing as well.

**What would change it:** wgpu taking instances from a buffer on the card, plus refit; or a need for platforms other than Windows with NVIDIA.

Not measured: wgpu's pipeline cache, and mixing raw Vulkan calls into wgpu (possible through `as_hal`, but then we carry both).

## 2. How pieces enter the acceleration structure

`inst`: instances of one unit box in the top level structure. `mesh`: one triangle mesh of all boxes. `aabb`: procedural boxes, tested exactly in the shader. `refit`: built at the first time sample of a frame, then updated. With one time sample there is nothing to refit, that row only shows the cost of the flag.

<!-- accel -->
| Boxes | Time samples | Variant | Build, ms per sample | Trace, ms per sample | Frame on the GPU, ms | Frame wall, ms | CPU recording, ms |
|---|---|---|---|---|---|---|---|
| 3,000 | 1 | inst/fastbuild | 0.220 / 0.225 | 1.685 / 2.231 | 1.93 / 2.48 | 2.27 / 2.87 | 0.08 / 0.12 |
| 3,000 | 1 | inst/fasttrace | 0.216 / 0.222 | 1.664 / 2.671 | 1.91 / 2.92 | 2.25 / 3.28 | 0.07 / 0.14 |
| 3,000 | 1 | inst/refit | 0.216 / 0.222 | 1.751 / 6.126 | 2.00 / 6.37 | 2.33 / 6.60 | 0.07 / 0.12 |
| 3,000 | 1 | mesh/fastbuild | 0.451 / 0.729 | 1.677 / 2.150 | 2.17 / 2.74 | 2.50 / 3.15 | 0.08 / 0.14 |
| 3,000 | 1 | mesh/fasttrace | 0.613 / 0.902 | 1.778 / 6.262 | 2.41 / 7.18 | 2.79 / 7.48 | 0.09 / 0.16 |
| 3,000 | 1 | mesh/refit | 0.557 / 0.882 | 1.687 / 5.592 | 2.27 / 7.00 | 2.64 / 7.34 | 0.08 / 0.15 |
| 3,000 | 1 | aabb/fastbuild | 0.291 / 0.303 | 1.754 / 2.198 | 2.07 / 2.52 | 2.44 / 3.00 | 0.09 / 0.16 |
| 3,000 | 1 | aabb/fasttrace | 0.339 / 0.358 | 1.742 / 6.291 | 2.11 / 6.66 | 2.47 / 7.20 | 0.09 / 0.16 |
| 3,000 | 1 | aabb/refit | 0.338 / 0.357 | 1.746 / 5.561 | 2.10 / 5.91 | 2.47 / 6.86 | 0.09 / 0.16 |
| 3,000 | 8 | inst/fastbuild | 0.133 / 0.138 | 0.899 / 1.284 | 8.31 / 11.39 | 8.68 / 11.91 | 0.10 / 0.26 |
| 3,000 | 8 | inst/fasttrace | 0.133 / 0.157 | 0.887 / 1.308 | 8.23 / 11.66 | 8.49 / 11.96 | 0.09 / 0.20 |
| 3,000 | 8 | inst/refit | 0.030 / 0.031 | 0.896 / 1.330 | 7.47 / 10.94 | 7.77 / 11.44 | 0.08 / 0.12 |
| 3,000 | 8 | mesh/fastbuild | 0.253 / 0.624 | 0.899 / 1.287 | 9.26 / 12.97 | 9.61 / 13.25 | 0.14 / 0.22 |
| 3,000 | 8 | mesh/fasttrace | 0.340 / 0.365 | 0.904 / 1.324 | 10.03 / 13.42 | 10.39 / 13.79 | 0.15 / 0.19 |
| 3,000 | 8 | mesh/refit | 0.116 / 0.120 | 0.864 / 1.292 | 7.90 / 11.36 | 8.25 / 11.75 | 0.10 / 0.15 |
| 3,000 | 8 | aabb/fastbuild | 0.165 / 0.228 | 0.898 / 1.316 | 8.55 / 11.97 | 9.04 / 12.28 | 0.13 / 0.29 |
| 3,000 | 8 | aabb/fasttrace | 0.183 / 0.191 | 0.886 / 1.306 | 8.60 / 12.19 | 8.98 / 12.68 | 0.13 / 0.26 |
| 3,000 | 8 | aabb/refit | 0.051 / 0.052 | 0.888 / 1.336 | 7.56 / 11.13 | 7.92 / 11.58 | 0.10 / 0.17 |
| 3,000 | 16 | inst/fastbuild | 0.133 / 0.145 | 0.901 / 1.127 | 16.62 / 20.25 | 16.98 / 20.56 | 0.14 / 0.18 |
| 3,000 | 16 | inst/fasttrace | 0.132 / 0.133 | 0.896 / 1.107 | 16.53 / 19.91 | 16.87 / 20.29 | 0.14 / 0.17 |
| 3,000 | 16 | inst/refit | 0.023 / 0.023 | 1.035 / 1.083 | 17.01 / 17.78 | 17.33 / 18.06 | 0.10 / 0.14 |
| 3,000 | 16 | mesh/fastbuild | 0.252 / 0.270 | 0.919 / 1.100 | 18.88 / 21.79 | 19.30 / 22.83 | 0.20 / 0.26 |
| 3,000 | 16 | mesh/fasttrace | 0.337 / 0.505 | 1.046 / 1.087 | 22.27 / 22.92 | 22.69 / 23.35 | 0.23 / 0.43 |
| 3,000 | 16 | mesh/refit | 0.101 / 0.119 | 0.905 / 1.132 | 16.21 / 19.82 | 16.56 / 20.34 | 0.15 / 0.18 |
| 3,000 | 16 | aabb/fastbuild | 0.164 / 0.327 | 1.087 / 1.116 | 20.14 / 20.71 | 20.53 / 21.14 | 0.20 / 0.25 |
| 3,000 | 16 | aabb/fasttrace | 0.182 / 0.199 | 0.904 / 1.106 | 17.46 / 20.69 | 17.86 / 21.09 | 0.21 / 0.25 |
| 3,000 | 16 | aabb/refit | 0.041 / 0.042 | 1.063 / 1.103 | 17.74 / 18.44 | 18.24 / 18.91 | 0.14 / 0.17 |
| 100,000 | 1 | inst/fastbuild | 0.387 / 0.401 | 1.133 / 1.214 | 1.59 / 1.97 | 1.86 / 5.46 | 0.04 / 0.06 |
| 100,000 | 1 | inst/fasttrace | 0.445 / 0.529 | 1.141 / 1.214 | 1.66 / 2.03 | 1.90 / 2.62 | 0.04 / 0.06 |
| 100,000 | 1 | inst/refit | 0.444 / 0.499 | 1.136 / 1.220 | 1.65 / 3.03 | 1.90 / 5.98 | 0.04 / 0.06 |
| 100,000 | 1 | mesh/fastbuild | 1.775 / 1.877 | 1.131 / 1.201 | 3.01 / 3.76 | 3.28 / 4.10 | 0.05 / 0.07 |
| 100,000 | 1 | mesh/fasttrace | 2.331 / 6.592 | 1.237 / 1.323 | 3.67 / 8.04 | 3.95 / 8.28 | 0.05 / 0.07 |
| 100,000 | 1 | mesh/refit | 2.006 / 6.483 | 1.170 / 1.234 | 3.27 / 7.96 | 3.55 / 8.51 | 0.05 / 0.08 |
| 100,000 | 1 | aabb/fastbuild | 0.468 / 0.498 | 1.321 / 1.439 | 1.83 / 2.12 | 2.09 / 2.46 | 0.05 / 0.07 |
| 100,000 | 1 | aabb/fasttrace | 0.633 / 1.385 | 1.290 / 1.384 | 1.96 / 6.26 | 2.24 / 6.72 | 0.05 / 0.07 |
| 100,000 | 1 | aabb/refit | 0.641 / 0.740 | 1.288 / 1.382 | 1.96 / 2.21 | 2.23 / 2.81 | 0.05 / 0.07 |
| 100,000 | 8 | inst/fastbuild | 0.272 / 0.305 | 0.607 / 1.014 | 7.38 / 10.87 | 7.67 / 11.20 | 0.09 / 0.13 |
| 100,000 | 8 | inst/fasttrace | 0.276 / 0.304 | 0.625 / 1.021 | 7.54 / 10.94 | 7.83 / 11.24 | 0.09 / 0.12 |
| 100,000 | 8 | inst/refit | 0.086 / 0.088 | 0.627 / 1.000 | 6.05 / 9.19 | 6.31 / 9.65 | 0.07 / 0.11 |
| 100,000 | 8 | mesh/fastbuild | 1.139 / 1.548 | 0.661 / 1.031 | 14.96 / 18.26 | 15.31 / 18.57 | 0.13 / 0.16 |
| 100,000 | 8 | mesh/fasttrace | 1.548 / 1.934 | 0.659 / 1.033 | 18.31 / 21.59 | 21.17 / 21.98 | 0.14 / 0.23 |
| 100,000 | 8 | mesh/refit | 0.435 / 0.819 | 0.630 / 0.706 | 9.06 / 12.34 | 9.38 / 12.70 | 0.10 / 0.17 |
| 100,000 | 8 | aabb/fastbuild | 0.287 / 0.306 | 0.726 / 1.135 | 8.22 / 11.57 | 8.57 / 11.92 | 0.13 / 0.19 |
| 100,000 | 8 | aabb/fasttrace | 0.380 / 0.718 | 0.704 / 1.107 | 8.81 / 12.18 | 9.13 / 12.61 | 0.12 / 0.17 |
| 100,000 | 8 | aabb/refit | 0.101 / 0.192 | 0.704 / 1.113 | 6.58 / 9.85 | 6.86 / 10.16 | 0.10 / 0.13 |
| 100,000 | 16 | inst/fastbuild | 0.272 / 0.449 | 0.610 / 0.815 | 14.80 / 18.41 | 15.24 / 18.73 | 0.14 / 0.24 |
| 100,000 | 16 | inst/fasttrace | 0.277 / 0.472 | 0.625 / 0.825 | 15.11 / 18.47 | 15.70 / 18.82 | 0.14 / 0.24 |
| 100,000 | 16 | inst/refit | 0.072 / 0.085 | 0.630 / 0.845 | 11.93 / 15.48 | 12.24 / 15.78 | 0.11 / 0.15 |
| 100,000 | 16 | mesh/fastbuild | 1.173 / 1.354 | 0.685 / 0.879 | 33.01 / 33.87 | 33.42 / 34.26 | 0.21 / 0.38 |
| 100,000 | 16 | mesh/fasttrace | 1.725 / 1.767 | 0.641 / 0.866 | 39.05 / 39.84 | 39.49 / 40.28 | 0.24 / 0.32 |
| 100,000 | 16 | mesh/refit | 0.374 / 0.567 | 0.669 / 0.879 | 18.04 / 21.41 | 18.38 / 21.77 | 0.16 / 0.20 |
| 100,000 | 16 | aabb/fastbuild | 0.288 / 0.332 | 0.748 / 0.956 | 16.77 / 20.19 | 17.32 / 20.73 | 0.21 / 0.37 |
| 100,000 | 16 | aabb/fasttrace | 0.381 / 0.568 | 0.721 / 0.923 | 17.96 / 21.33 | 18.56 / 21.77 | 0.21 / 0.32 |
| 100,000 | 16 | aabb/refit | 0.082 / 0.096 | 0.711 / 0.924 | 12.88 / 16.41 | 13.26 / 16.75 | 0.14 / 0.17 |
<!-- /accel -->

Moving the boxes costs under 0.01 ms (S) and about 0.05 ms (L) per time sample and is part of the frame. Memory is what the driver asks for:

<!-- memory -->
| Boxes | Variant | Structures, MB | Scratch, MB | Input for the build, MB |
|---|---|---|---|---|
| 3,000 | inst/fastbuild | 0.53 | 0.25 | 0.19 |
| 3,000 | inst/fasttrace | 0.91 | 0.33 | 0.19 |
| 3,000 | inst/refit | 1.05 | 0.24 | 0.19 |
| 3,000 | mesh/fastbuild | 1.96 | 0.30 | 0.72 |
| 3,000 | mesh/fasttrace | 2.53 | 0.77 | 0.72 |
| 3,000 | mesh/refit | 2.28 | 0.15 | 0.72 |
| 3,000 | aabb/fastbuild | 0.08 | 0.23 | 0.07 |
| 3,000 | aabb/fasttrace | 0.12 | 0.23 | 0.07 |
| 3,000 | aabb/refit | 0.15 | 0.22 | 0.07 |
| 100,000 | inst/fastbuild | 17.35 | 8.24 | 6.40 |
| 100,000 | inst/fasttrace | 30.15 | 10.95 | 6.40 |
| 100,000 | inst/refit | 34.69 | 7.85 | 6.40 |
| 100,000 | mesh/fastbuild | 65.13 | 9.75 | 24.00 |
| 100,000 | mesh/fasttrace | 83.94 | 25.39 | 24.00 |
| 100,000 | mesh/refit | 75.89 | 4.80 | 24.00 |
| 100,000 | aabb/fastbuild | 2.51 | 7.62 | 2.40 |
| 100,000 | aabb/fasttrace | 3.75 | 7.62 | 2.40 |
| 100,000 | aabb/refit | 4.90 | 7.20 | 2.40 |
<!-- /memory -->

**Decision: instances of one unit box; the top level structure is rebuilt with `PREFER_FAST_BUILD` for every time sample.** It is the cheapest build among the full rebuilds and traces no slower than the others: the differences in tracing between the three ways are smaller than the noise, except that procedural boxes trace 16 to 23 % slower at 100,000. `PREFER_FAST_TRACE` bought nothing.

Refit within the shutter is a real but small gain: at 100,000 boxes 0.07 instead of 0.27 ms per time sample, 12 instead of 15 ms for a frame of 16. The contract should leave room for it (a flag per structure), but it is not the default: it saves 0.2 ms per time sample while film shaders will cost far more than this scene, its picture differs from a rebuilt one in a few pixels (question 8), and fast pieces make a refitted structure worse. How much worse was not measured.

Procedural boxes need the least memory by far (13 MB in all against 32 MB, scratch and input included, at 100,000). That is the way out if memory ever becomes the limit.

**What would change it:** pieces that are not boxes (then instances of several meshes, same scheme); hundreds of time samples per frame, where refit pays.

## 3. Ray query or ray tracing pipeline

`reorder` is the pipeline with `VK_EXT_ray_tracing_invocation_reorder` on the camera and reflection rays. The rock is marched in the ray generation shader, as in the query version.

<!-- pipeline -->
| Boxes | Time samples | Variant | Build, ms per sample | Trace, ms per sample | Frame on the GPU, ms | Frame wall, ms | CPU recording, ms |
|---|---|---|---|---|---|---|---|
| 3,000 | 1 | inst query | 0.211 / 0.221 | 1.540 / 1.912 | 1.78 / 2.15 | 2.03 / 2.40 | 0.03 / 0.05 |
| 3,000 | 1 | inst pipeline | 0.210 / 0.221 | 1.642 / 3.106 | 1.88 / 3.34 | 2.12 / 5.83 | 0.03 / 0.05 |
| 3,000 | 1 | inst reorder | 0.211 / 0.222 | 1.829 / 3.495 | 2.07 / 3.74 | 2.33 / 6.55 | 0.03 / 0.06 |
| 3,000 | 1 | mesh query | 0.427 / 0.779 | 1.641 / 1.796 | 2.11 / 3.31 | 2.38 / 6.36 | 0.04 / 0.06 |
| 3,000 | 1 | mesh pipeline | 0.426 / 0.460 | 1.650 / 1.909 | 2.11 / 3.58 | 2.36 / 5.89 | 0.04 / 0.07 |
| 3,000 | 1 | mesh reorder | 0.425 / 0.471 | 1.742 / 2.303 | 2.20 / 6.38 | 2.46 / 6.62 | 0.05 / 0.07 |
| 3,000 | 8 | inst query | 0.136 / 0.190 | 0.908 / 1.335 | 8.42 / 11.88 | 8.72 / 12.26 | 0.09 / 0.15 |
| 3,000 | 8 | inst pipeline | 0.135 / 0.164 | 0.923 / 1.326 | 8.52 / 12.21 | 8.87 / 12.50 | 0.10 / 0.14 |
| 3,000 | 8 | inst reorder | 0.135 / 0.518 | 1.043 / 1.469 | 9.53 / 13.12 | 9.97 / 13.68 | 0.11 / 0.15 |
| 3,000 | 8 | mesh query | 0.256 / 0.338 | 0.909 / 1.304 | 9.39 / 12.91 | 9.70 / 13.19 | 0.13 / 0.23 |
| 3,000 | 8 | mesh pipeline | 0.258 / 0.283 | 0.957 / 1.390 | 9.76 / 13.26 | 10.23 / 13.96 | 0.13 / 0.16 |
| 3,000 | 8 | mesh reorder | 0.256 / 0.277 | 0.990 / 1.420 | 10.04 / 13.72 | 10.47 / 14.20 | 0.15 / 0.27 |
| 3,000 | 16 | inst query | 0.133 / 0.145 | 0.914 / 1.107 | 16.83 / 19.99 | 17.30 / 20.42 | 0.15 / 0.27 |
| 3,000 | 16 | inst pipeline | 0.133 / 0.174 | 0.957 / 1.129 | 17.74 / 20.60 | 19.95 / 21.24 | 0.17 / 0.34 |
| 3,000 | 16 | inst reorder | 0.133 / 0.145 | 1.027 / 1.219 | 18.72 / 21.77 | 19.22 / 22.52 | 0.20 / 0.42 |
| 3,000 | 16 | mesh query | 0.254 / 0.418 | 0.925 / 1.112 | 20.80 / 22.15 | 21.34 / 22.59 | 0.22 / 0.37 |
| 3,000 | 16 | mesh pipeline | 0.253 / 0.400 | 0.928 / 1.139 | 19.02 / 22.43 | 19.66 / 23.05 | 0.24 / 0.50 |
| 3,000 | 16 | mesh reorder | 0.253 / 0.283 | 1.119 / 1.197 | 22.49 / 23.34 | 22.96 / 24.03 | 0.26 / 0.49 |
| 100,000 | 1 | inst query | 0.399 / 0.407 | 1.187 / 1.251 | 1.65 / 1.73 | 1.93 / 5.71 | 0.04 / 0.07 |
| 100,000 | 1 | inst pipeline | 0.404 / 0.413 | 1.229 / 1.298 | 1.70 / 2.14 | 1.96 / 6.29 | 0.04 / 0.06 |
| 100,000 | 1 | inst reorder | 0.399 / 0.410 | 1.716 / 6.116 | 2.19 / 6.79 | 2.45 / 7.42 | 0.04 / 0.06 |
| 100,000 | 1 | mesh query | 1.870 / 1.944 | 1.209 / 1.252 | 3.18 / 3.30 | 3.44 / 3.83 | 0.04 / 0.06 |
| 100,000 | 1 | mesh pipeline | 1.875 / 2.112 | 1.258 / 1.713 | 3.24 / 7.73 | 3.51 / 10.76 | 0.04 / 0.07 |
| 100,000 | 1 | mesh reorder | 1.867 / 3.262 | 1.383 / 1.442 | 3.36 / 4.82 | 3.62 / 8.22 | 0.05 / 0.09 |
| 100,000 | 8 | inst query | 0.272 / 0.298 | 0.625 / 1.028 | 7.53 / 10.77 | 7.89 / 11.23 | 0.11 / 0.20 |
| 100,000 | 8 | inst pipeline | 0.273 / 0.307 | 0.633 / 1.063 | 7.59 / 11.32 | 7.93 / 11.65 | 0.11 / 0.22 |
| 100,000 | 8 | inst reorder | 0.273 / 0.365 | 0.903 / 1.307 | 9.77 / 13.34 | 10.16 / 13.64 | 0.12 / 0.16 |
| 100,000 | 8 | mesh query | 1.155 / 1.567 | 0.658 / 1.065 | 15.27 / 18.55 | 15.80 / 18.91 | 0.15 / 0.28 |
| 100,000 | 8 | mesh pipeline | 1.158 / 1.568 | 0.662 / 1.067 | 15.47 / 18.83 | 15.84 / 19.26 | 0.16 / 0.24 |
| 100,000 | 8 | mesh reorder | 1.143 / 1.541 | 0.744 / 1.167 | 16.04 / 19.23 | 16.61 / 19.69 | 0.18 / 0.24 |
| 100,000 | 16 | inst query | 0.272 / 0.437 | 0.620 / 0.814 | 14.93 / 18.26 | 15.39 / 18.94 | 0.15 / 0.23 |
| 100,000 | 16 | inst pipeline | 0.273 / 0.458 | 0.653 / 0.841 | 15.55 / 18.69 | 16.16 / 19.02 | 0.16 / 0.28 |
| 100,000 | 16 | inst reorder | 0.273 / 0.449 | 0.925 / 1.129 | 20.50 / 23.29 | 20.86 / 23.67 | 0.19 / 0.22 |
| 100,000 | 16 | mesh query | 1.219 / 1.370 | 0.644 / 0.842 | 32.63 / 33.47 | 33.06 / 33.90 | 0.22 / 0.26 |
| 100,000 | 16 | mesh pipeline | 1.190 / 1.360 | 0.679 / 0.867 | 33.14 / 33.78 | 33.58 / 34.22 | 0.24 / 0.35 |
| 100,000 | 16 | mesh reorder | 1.180 / 1.367 | 0.762 / 0.953 | 34.45 / 35.11 | 34.98 / 35.64 | 0.27 / 0.35 |
<!-- /pipeline -->

**Decision: ray queries in a compute shader.** The two are 0 to 7 % apart, always in favour of the query, but that is less than the noise: speed does not decide this. The query needs no shader table and no payloads, can be cut into tiles freely and runs on the compute queue. Reordering costs more than it brings here, because all hits share one short shader.

**What would change it:** films with many long, different materials. There the pipeline could compile each look apart (see question 5) and reordering could pay. That case was **not measured**: the scene has one material. Procedural shapes in the pipeline were not measured either.

## 4. How the distance field joins

"In shader": ask the boxes first, then march the rock no further than their hit. "In accel": the rock is one procedural shape (its bounding box) in the structure and is marched when the ray reaches it.

<!-- field -->
| Boxes | Time samples | Variant | Build, ms per sample | Trace, ms per sample | Frame on the GPU, ms | Frame wall, ms | CPU recording, ms |
|---|---|---|---|---|---|---|---|
| 3,000 | 1 | inst, field in shader | 0.145 / 0.149 | 0.955 / 1.024 | 1.12 / 1.20 | 1.34 / 1.70 | 0.04 / 0.06 |
| 3,000 | 1 | inst, field in accel | 0.146 / 0.151 | 0.978 / 1.036 | 1.15 / 1.21 | 1.36 / 1.44 | 0.04 / 0.06 |
| 3,000 | 1 | mesh, field in shader | 0.280 / 0.297 | 0.952 / 1.018 | 1.26 / 1.33 | 1.48 / 1.57 | 0.05 / 0.07 |
| 3,000 | 1 | mesh, field in accel | 0.281 / 0.293 | 0.985 / 3.612 | 1.29 / 3.92 | 1.51 / 4.14 | 0.05 / 0.06 |
| 3,000 | 1 | aabb, field in shader | 0.181 / 0.187 | 0.999 / 1.424 | 1.20 / 1.63 | 1.44 / 1.85 | 0.05 / 0.07 |
| 3,000 | 1 | aabb, field in accel | 0.182 / 0.191 | 1.082 / 3.836 | 1.28 / 4.04 | 1.51 / 4.31 | 0.05 / 0.08 |
| 3,000 | 8 | inst, field in shader | 0.133 / 0.157 | 0.893 / 1.323 | 8.26 / 11.74 | 8.59 / 12.05 | 0.10 / 0.12 |
| 3,000 | 8 | inst, field in accel | 0.136 / 0.168 | 0.922 / 1.318 | 8.52 / 11.78 | 8.83 / 12.03 | 0.10 / 0.12 |
| 3,000 | 8 | mesh, field in shader | 0.253 / 0.280 | 0.907 / 1.320 | 9.33 / 12.86 | 9.69 / 13.20 | 0.13 / 0.17 |
| 3,000 | 8 | mesh, field in accel | 0.253 / 0.316 | 0.882 / 1.290 | 9.13 / 12.61 | 9.45 / 12.91 | 0.13 / 0.15 |
| 3,000 | 8 | aabb, field in shader | 0.165 / 0.174 | 0.902 / 1.328 | 8.58 / 11.99 | 8.93 / 12.38 | 0.13 / 0.16 |
| 3,000 | 8 | aabb, field in accel | 0.165 / 0.189 | 0.993 / 1.398 | 9.30 / 12.54 | 9.66 / 12.90 | 0.14 / 0.24 |
| 3,000 | 16 | inst, field in shader | 0.133 / 0.164 | 0.898 / 1.112 | 16.60 / 20.01 | 17.15 / 20.41 | 0.15 / 0.20 |
| 3,000 | 16 | inst, field in accel | 0.135 / 0.136 | 0.904 / 1.112 | 16.72 / 20.10 | 17.18 / 20.54 | 0.14 / 0.20 |
| 3,000 | 16 | mesh, field in shader | 0.253 / 0.285 | 0.925 / 1.812 | 21.10 / 33.36 | 21.53 / 33.79 | 0.21 / 0.26 |
| 3,000 | 16 | mesh, field in accel | 0.253 / 0.436 | 0.892 / 1.109 | 18.53 / 21.98 | 18.93 / 22.38 | 0.21 / 0.25 |
| 3,000 | 16 | aabb, field in shader | 0.164 / 0.179 | 0.900 / 1.117 | 17.09 / 20.73 | 17.65 / 21.18 | 0.21 / 0.25 |
| 3,000 | 16 | aabb, field in accel | 0.164 / 0.180 | 1.160 / 1.925 | 21.28 / 33.49 | 21.64 / 34.09 | 0.20 / 0.29 |
| 100,000 | 1 | inst, field in shader | 0.387 / 0.392 | 1.103 / 1.163 | 1.56 / 2.16 | 1.83 / 5.26 | 0.04 / 0.06 |
| 100,000 | 1 | inst, field in accel | 0.392 / 0.397 | 1.235 / 1.276 | 1.70 / 1.74 | 1.96 / 2.45 | 0.04 / 0.06 |
| 100,000 | 1 | mesh, field in shader | 1.780 / 3.025 | 1.133 / 1.178 | 3.02 / 4.24 | 3.29 / 7.37 | 0.05 / 0.07 |
| 100,000 | 1 | mesh, field in accel | 1.781 / 3.029 | 1.265 / 2.044 | 3.15 / 7.28 | 3.43 / 7.54 | 0.05 / 0.07 |
| 100,000 | 1 | aabb, field in shader | 0.472 / 0.500 | 1.329 / 1.853 | 1.84 / 2.37 | 2.11 / 2.68 | 0.05 / 0.08 |
| 100,000 | 1 | aabb, field in accel | 0.468 / 0.510 | 1.940 / 2.097 | 2.46 / 2.82 | 2.72 / 3.58 | 0.05 / 0.07 |
| 100,000 | 8 | inst, field in shader | 0.272 / 0.304 | 0.606 / 1.013 | 7.36 / 10.78 | 7.67 / 11.20 | 0.10 / 0.14 |
| 100,000 | 8 | inst, field in accel | 0.272 / 0.298 | 0.696 / 1.116 | 8.08 / 11.45 | 8.38 / 11.78 | 0.10 / 0.19 |
| 100,000 | 8 | mesh, field in shader | 1.142 / 1.552 | 0.654 / 1.024 | 14.91 / 18.52 | 15.30 / 18.90 | 0.15 / 0.25 |
| 100,000 | 8 | mesh, field in accel | 1.143 / 1.556 | 0.695 / 1.079 | 15.44 / 18.72 | 15.80 / 19.08 | 0.15 / 0.17 |
| 100,000 | 8 | aabb, field in shader | 0.289 / 0.313 | 0.733 / 1.160 | 8.29 / 11.72 | 8.67 / 12.24 | 0.15 / 0.24 |
| 100,000 | 8 | aabb, field in accel | 0.289 / 0.311 | 1.043 / 1.459 | 10.79 / 14.31 | 11.09 / 14.66 | 0.14 / 0.21 |
| 100,000 | 16 | inst, field in shader | 0.272 / 0.463 | 0.611 / 0.815 | 14.80 / 18.36 | 15.24 / 18.69 | 0.14 / 0.18 |
| 100,000 | 16 | inst, field in accel | 0.273 / 0.454 | 0.689 / 0.891 | 16.06 / 19.52 | 16.41 / 19.86 | 0.14 / 0.19 |
| 100,000 | 16 | mesh, field in shader | 1.187 / 1.355 | 0.644 / 0.841 | 32.66 / 33.23 | 33.07 / 33.80 | 0.21 / 0.31 |
| 100,000 | 16 | mesh, field in accel | 1.201 / 1.354 | 0.705 / 0.898 | 33.68 / 34.32 | 34.13 / 34.91 | 0.22 / 0.31 |
| 100,000 | 16 | aabb, field in shader | 0.289 / 0.454 | 0.760 / 0.945 | 17.12 / 20.04 | 17.74 / 20.48 | 0.21 / 0.30 |
| 100,000 | 16 | aabb, field in accel | 0.290 / 0.457 | 1.093 / 1.263 | 24.04 / 25.41 | 24.42 / 25.84 | 0.21 / 0.27 |
<!-- /field -->

**Decision: march the field in the shader and compare by distance.** At 3,000 boxes instances and mesh are equal within the noise. At 100,000 the structure costs 12 to 15 % more tracing with instances, 6 to 12 % with the mesh and 42 to 46 % with procedural boxes: with a procedural shape inside, the driver has to hand control back to the shader during the walk through the structure. In the shader the march also gets the distance of the nearest box as its limit from the start.

The two pictures differ in a few thousand pixels at edges, because the marches end at different places.

**What would change it:** many separate fields far apart, each with its own small box. The structure would then skip the empty space between them. Not measured; here there is one field.

## 5. Slang or GLSL

The common scene plus a generated film file with look functions that all differ and are all used. The same text compiles in both languages, through small files with type names. For a cold compile a constant in the film's file changes every time, so neither the compiler nor the driver has seen the source; the owner's shader cache was not touched. Both compilers run inside the process.

<!-- compile -->
Lines in the shader: 934, of them 616 in the film's file. Opening the compiler library once per process: Slang 81 ms, shaderc 1 ms.

| Language | Optimizer | Source to SPIR-V, ms | Driver, cold, ms | Driver, cold, its optimizer off, ms | One line changed to ready pipeline, ms | Driver's cache, ms | Our cache file, ms | SPIR-V, KB |
|---|---|---|---|---|---|---|---|---|
| slang | on | 86.9 / 91.6 | 1918 / 2004 | 1902 / 2084 | 2003 / 2108 | 1.0 / 1.1 | 1.2 / 1.7 | 84 |
| glsl | off | 11.5 / 13.2 | 2149 / 2229 | 2113 / 2210 | 2160 / 2241 | 1.0 / 1.1 | 1.2 / 1.4 | 118 |
| glsl | on | 1950.9 / 2112.8 | 1616 / 1806 | 1634 / 1738 | 3589 / 3919 | 1.5 / 1.9 | 2.0 / 2.2 | 1328 |
<!-- /compile -->

**Decision: Slang.** Both languages give the same pixels to the last bit (question 8), so nothing about the picture depends on this.
- **Messages.** Both name the right file and line in the film's include. Slang adds the column, the source line and what it expected. For a missing semicolon both point at the start of the next line, as compilers do.
- **Time.** Slang needs 87 ms to SPIR-V, GLSL 12 ms. It does not matter: the driver takes 1.6 to 2.1 s for a shader it has not seen. shaderc's optimizer must stay off: it takes 2 s and blows the code up to 1.3 MB.

For the contracts:
- A reload after a one-line change takes **2.0 s**. The old picture must keep running while the new pipeline compiles on another thread.
- Our own `VkPipelineCache` file brings a known shader back in **1.2 ms**. This is what removes the compile at every start of a process.
- Asking the driver not to optimize saves nothing.
- Do not rename types with `#define` in shared Slang code. With `#define vec3 float3` a missing semicolon was reported in the file of the `#define`, not in the film's. `typealias` fixed it.
- Slang adds a warning (E41012) and "import failed" lines to every message. The engine should declare the ray query capability and show only the errors.

**What would change it:** a Slang bug that blocks a film. The files are written so that the shared part compiles as GLSL too.

Not measured: whether splitting the film's look into its own small pipeline shortens the 2 s (worth a try, the driver's time is the whole wait); precompiled Slang modules (they could only save part of the 87 ms); the running speed of GLSL against Slang; the driver's own cache in a new process (the "driver's cache" column is a second compile in the same process).

Literal messages for deliberate mistakes in the film's own included file (`film.inc`). Paths are shortened:

<!-- errors -->
**unknown name**, really at `film.inc:68`

Slang:
```text
error[E30015]: undefined identifier
  --> .../out/compile/film.inc:68:16
   |
68 | float seam = wobble * smoothstep(0.483 * 0.1, 0.12, ring);
   |              ^^^^^^ undefined identifier 'wobble'.
---'
warning[E41012]: profile implicitly upgraded
   --> .../out/compile/trace.slang:124:6
    |
124 | void main(uint3 id : SV_DispatchThreadID) {
    |      ^^^^ entry point 'main' uses additional capabilities that are not part of the specified profile 'spirv_1_5'. The profile setting is automatically updated to include these capabilities: 'spvRayQueryKHR'
----'
error[E39999]: import failed due to compilation error
fatal error[E40003]: compilation ceased
abort compilation: fatal error[E40003]: compilation ceased
```
GLSL (shaderc):
```text
.../out/compile/film.inc:68: error: 'wobble' : undeclared identifier
```

**wrong type**, really at `film.inc:67`

Slang:
```text
error[E30019]: type mismatch in expression
  --> .../out/compile/film.inc:67:18
   |
67 | float ring = p + abs(fract(length(q.xz) * 4.145 + b) - 0.5);
   |                ^ expected an expression of type 'float', got 'vector<float,3>'
---'
warning[E41012]: profile implicitly upgraded
   --> .../out/compile/trace.slang:124:6
    |
124 | void main(uint3 id : SV_DispatchThreadID) {
    |      ^^^^ entry point 'main' uses additional capabilities that are not part of the specified profile 'spirv_1_5'. The profile setting is automatically updated to include these capabilities: 'spvRayQueryKHR'
----'
error[E39999]: import failed due to compilation error
fatal error[E40003]: compilation ceased
abort compilation: fatal error[E40003]: compilation ceased
```
GLSL (shaderc):
```text
.../out/compile/film.inc:67: error: '=' :  cannot convert from ' temp highp 3-component vector of float' to ' temp highp float'
```

**missing semicolon**, really at `film.inc:68`

Slang:
```text
error[E20001]: unexpected token
  --> .../out/compile/film.inc:69:3
   |
69 | vec3 tint = mix(base, vec3(0.837, 0.115, 0.364), a * seam);
   | ^^^^ unexpected identifier, expected ';'
---'
warning[E41012]: profile implicitly upgraded
   --> .../out/compile/trace.slang:124:6
    |
124 | void main(uint3 id : SV_DispatchThreadID) {
    |      ^^^^ entry point 'main' uses additional capabilities that are not part of the specified profile 'spirv_1_5'. The profile setting is automatically updated to include these capabilities: 'spvRayQueryKHR'
----'
error[E39999]: import failed due to compilation error
fatal error[E40003]: compilation ceased
abort compilation: fatal error[E40003]: compilation ceased
```
GLSL (shaderc):
```text
.../out/compile/film.inc:69: error: '' :  syntax error, unexpected VEC3, expecting COMMA or SEMICOLON
```
<!-- /errors -->

## 6. Do the passes add up

"build" is the top level structure of all boxes. "Whole" is measured in separate frames that carry only a first and a last timestamp.

<!-- timing -->
| Boxes | Time samples | clear | move | build | trace | Sum of passes | Whole, two timestamps only | Wall, all timestamps | Wall, none |
|---|---|---|---|---|---|---|---|---|---|
| 3,000 | 1 | 0.021 / 0.021 | 0.005 / 0.006 | 0.213 / 0.218 | 1.602 / 1.698 | 1.84 / 1.94 | 1.85 / 1.94 | 1.94 / 4.83 | 1.94 / 6.44 |
| 3,000 | 8 | 0.017 / 0.017 | 0.034 / 0.038 | 1.210 / 1.424 | 8.413 / 12.092 | 9.69 / 13.45 | 9.66 / 13.53 | 9.87 / 14.29 | 9.82 / 13.59 |
| 3,000 | 16 | 0.017 / 0.019 | 0.067 / 0.072 | 2.135 / 2.380 | 14.127 / 17.798 | 16.57 / 20.09 | 16.56 / 20.31 | 17.85 / 22.09 | 17.13 / 21.58 |
| 100,000 | 1 | 0.020 / 0.021 | 0.025 / 0.026 | 0.399 / 0.412 | 1.191 / 1.273 | 1.63 / 1.73 | 1.64 / 1.99 | 1.73 / 2.20 | 1.73 / 6.71 |
| 100,000 | 8 | 0.017 / 0.017 | 0.162 / 0.164 | 2.252 / 2.354 | 5.431 / 8.386 | 7.96 / 10.86 | 7.94 / 11.43 | 8.21 / 11.04 | 8.16 / 11.73 |
| 100,000 | 16 | 0.017 / 0.018 | 0.325 / 0.330 | 4.485 / 7.550 | 10.504 / 13.652 | 15.44 / 18.88 | 15.31 / 19.11 | 15.67 / 19.48 | 15.77 / 19.37 |
<!-- /timing -->

**Decision: timestamps per pass, always on.** The sum of the passes and the whole agree within 1 %, and the timestamps cost nothing that can be seen in the wall time. This holds because every pass ends in a full barrier; passes that overlap on purpose cannot be added up like this, and the engine's report must say which ones do. Wall time is about 0.1 to 1.3 ms longer than GPU time per submission.

**What would change it:** passes running at the same time on two queues.

## 7. Gentle mode

100,000 boxes, 100 time samples: a frame that is heavy on purpose. The frame is cut where the learned costs of its parts fill the target; within a time sample it is cut into rows. A second process asks 60 times a second for a tiny piece of GPU work and notes how long it waits. Settings take turns, 5 rounds of 4 frames each.

<!-- gentle -->
1 submission(s) waiting on the card at most. The second process alone: 0.20 / 4.21 ms, worst 7.08 ms.

| Queue | Global priority | Target, ms | Submissions | Longest submission, ms | Worst, ms | Frame wall, ms | Against whole | Second process waits, ms | Worst, ms |
|---|---|---|---|---|---|---|---|---|---|
| Graphics | Default | whole | 1 | 147.3 / 190.8 | 193.3 | 148.1 / 192.5 | +0 % | 0.57 / 2.87 | 4.02 |
| Graphics | Default | 16.0 | 8 | 19.0 / 21.5 | 25.9 | 132.8 / 161.8 | -10 % | 0.52 / 2.85 | 3.60 |
| Graphics | Default | 8.0 | 15 | 11.5 / 16.5 | 16.6 | 130.2 / 186.1 | -12 % | 0.51 / 2.88 | 4.37 |
| Graphics | Default | 4.0 | 33 | 7.4 / 8.8 | 11.2 | 137.8 / 197.0 | -7 % | 0.48 / 2.61 | 3.24 |
| Graphics | Low | whole | 1 | 138.5 / 172.1 | 173.8 | 140.0 / 173.0 | +0 % | 0.38 / 2.34 | 3.58 |
| Graphics | Low | 16.0 | 8 | 18.7 / 21.9 | 25.2 | 127.5 / 147.1 | -9 % | 0.33 / 2.28 | 7.69 |
| Graphics | Low | 8.0 | 15 | 11.4 / 12.8 | 14.9 | 132.0 / 149.3 | -6 % | 0.34 / 0.58 | 4.42 |
| Graphics | Low | 4.0 | 33 | 7.6 / 9.0 | 10.5 | 138.9 / 163.5 | -1 % | 0.35 / 0.76 | 2.92 |
| Compute | Default | whole | 1 | 122.2 / 177.0 | 185.6 | 122.8 / 177.7 | +0 % | 0.54 / 1.00 | 3.95 |
| Compute | Default | 16.0 | 7 | 19.3 / 21.7 | 24.3 | 116.9 / 150.9 | -5 % | 0.52 / 2.41 | 3.76 |
| Compute | Default | 8.0 | 14 | 11.5 / 14.3 | 14.6 | 114.4 / 160.3 | -7 % | 0.53 / 2.41 | 4.85 |
| Compute | Default | 4.0 | 29 | 7.5 / 10.0 | 10.2 | 120.8 / 192.9 | -2 % | 0.53 / 2.82 | 3.56 |
| Compute | Low | whole | 1 | 109.2 / 169.2 | 170.0 | 110.0 / 169.9 | +0 % | 0.56 / 2.91 | 3.72 |
| Compute | Low | 16.0 | 7 | 19.1 / 21.5 | 27.3 | 106.4 / 152.8 | -3 % | 0.56 / 3.09 | 3.61 |
| Compute | Low | 8.0 | 13 | 11.3 / 13.1 | 15.7 | 108.7 / 167.1 | -1 % | 0.54 / 3.23 | 5.22 |
| Compute | Low | 4.0 | 28 | 7.5 / 9.6 | 9.8 | 113.5 / 206.8 | +3 % | 0.52 / 3.11 | 4.34 |

2 submission(s) waiting on the card at most. The second process alone: 0.21 / 4.26 ms, worst 7.54 ms.

| Queue | Global priority | Target, ms | Submissions | Longest submission, ms | Worst, ms | Frame wall, ms | Against whole | Second process waits, ms | Worst, ms |
|---|---|---|---|---|---|---|---|---|---|
| Graphics | Default | whole | 1 | 140.9 / 183.4 | 201.5 | 141.6 / 184.2 | +0 % | 0.58 / 3.38 | 4.73 |
| Graphics | Default | 16.0 | 8 | 19.5 / 25.5 | 26.3 | 140.5 / 153.7 | -1 % | 0.53 / 3.33 | 4.46 |
| Graphics | Default | 8.0 | 16 | 11.7 / 14.2 | 15.0 | 128.9 / 145.8 | -9 % | 0.54 / 1.16 | 3.63 |
| Graphics | Default | 4.0 | 29 | 7.5 / 9.1 | 9.3 | 118.5 / 146.1 | -16 % | 0.50 / 1.17 | 3.63 |
| Graphics | Low | whole | 1 | 144.9 / 226.8 | 227.3 | 145.6 / 228.0 | +0 % | 0.36 / 0.50 | 3.41 |
| Graphics | Low | 16.0 | 7 | 19.3 / 25.7 | 38.2 | 106.4 / 223.8 | -27 % | 0.36 / 0.51 | 2.99 |
| Graphics | Low | 8.0 | 14 | 11.5 / 14.6 | 21.5 | 105.9 / 227.2 | -27 % | 0.34 / 0.45 | 0.55 |
| Graphics | Low | 4.0 | 29 | 7.4 / 9.3 | 10.5 | 108.2 / 228.7 | -26 % | 0.33 / 0.44 | 0.51 |
| Compute | Default | whole | 1 | 103.6 / 144.8 | 146.1 | 104.4 / 145.6 | +0 % | 0.48 / 0.80 | 3.59 |
| Compute | Default | 16.0 | 7 | 19.0 / 21.0 | 25.8 | 103.8 / 145.0 | -1 % | 0.45 / 0.76 | 2.82 |
| Compute | Default | 8.0 | 13 | 11.2 / 12.8 | 14.8 | 103.8 / 145.5 | -1 % | 0.46 / 0.74 | 1.93 |
| Compute | Default | 4.0 | 27 | 7.5 / 10.3 | 10.7 | 104.7 / 158.8 | +0 % | 0.50 / 0.90 | 1.87 |
| Compute | Low | whole | 1 | 104.1 / 142.7 | 144.5 | 104.8 / 144.7 | +0 % | 0.54 / 1.57 | 3.31 |
| Compute | Low | 16.0 | 7 | 19.1 / 22.4 | 26.0 | 103.4 / 145.1 | -1 % | 0.55 / 2.06 | 2.91 |
| Compute | Low | 8.0 | 13 | 11.3 / 12.9 | 14.8 | 103.6 / 144.9 | -1 % | 0.53 / 2.45 | 3.04 |
| Compute | Low | 4.0 | 27 | 7.2 / 9.7 | 9.9 | 105.3 / 160.8 | +1 % | 0.55 / 2.70 | 3.58 |
<!-- /gentle -->

**Decision: cut frames into submissions of about 16 ms and use low global priority on the graphics queue in gentle mode; no pauses between them.** What the numbers say:
- **Cutting costs nothing measurable.** Frame times against "whole" lie between -27 % and +3 %, which is the noise of the desktop. It is free only if a time sample is cut as rarely as possible: a first version with fixed bands of 32 rows made frames 5 times slower, since every dispatch waits for its slowest ray.
- **Cutting did not help the second process.** Its median wait was 0.3 to 0.6 ms in every setting and its worst 7.7 ms, about what it waits with no render running (worst 7.5 ms). This driver interrupts our compute work by itself.
- Low priority on the graphics queue lowered the median wait from about 0.5 to 0.35 ms, in both series. On the compute queue it changed nothing.
- The longest submission overshoots small targets: about 19 ms for 16, 11.5 for 8, 7.5 for 4.

So short submissions are there for other reasons: staying far from the driver's limit of about 2 s, stopping quickly, showing progress. With no cost, 16 ms is enough.

**What would change it:** a desktop that stutters all the same. An earlier film froze it with OpenGL and full-screen fragment draws; **that case was not measured**, nor was a second program with real work of its own (it would share the card with us), nor whether the owner's video dropped frames. Queue priority "high" was not tried. The limit of 2 s is taken from the earlier film, not tested.

## 8. Is the picture the same

SHA-256 over the raw 32-bit float pixels.

<!-- same -->
3,000 boxes, 8 time samples:

| Case | Identical | Differing pixels, by more than 1/255, largest | SHA-256 of the raw pixels |
|---|---|---|---|
| reference: film time 2.0, whole |  |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| 1 drawn twice in one process | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| 2 in a second process | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| 3a after frames 3, 1, 2 (another order of frames) | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| 3b bands from bottom to top | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| 4 in 50 submissions of bands of 64 rows | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| 4b cut by time, two submissions waiting | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| 5 acceleration structures (and device) made anew | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| extra: time samples summed in reverse | **no** | 1,786,841, 0, 2.38e-07 | `ad9839df0bae45f71e788398a04f5990fd2ddd7c911f900cbaf68ffa9120a35d` |
| extra: fast trace build | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| extra: refit within the frame | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| extra: mesh instead of instances | **no** | 183,312, 89, 0.137 | `b01fb829b6f5d6af4c522b1516d03fce1115c32a99a0164391d1d593fc14565f` |
| extra: ray tracing pipeline | **no** | 1,572,237, 91, 0.137 | `532091ab25b30b4318d36431cb5a9f2255202e342b8a348381d3b38f65028b4a` |
| extra: GLSL instead of Slang | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| extra: compute queue | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |
| extra: refit against refit, new device, after another frame | yes |  | `b5fb4c3b8b4d20275a750d80912e1d80a881566d3afde896cef69594a1823320` |

100,000 boxes, 8 time samples:

| Case | Identical | Differing pixels, by more than 1/255, largest | SHA-256 of the raw pixels |
|---|---|---|---|
| reference: film time 2.0, whole |  |  | `7ea77a802ca5aac5c8a296cedba201f9edaf98a6154219d576dec20b165e2630` |
| 1 drawn twice in one process | yes |  | `7ea77a802ca5aac5c8a296cedba201f9edaf98a6154219d576dec20b165e2630` |
| 2 in a second process | yes |  | `7ea77a802ca5aac5c8a296cedba201f9edaf98a6154219d576dec20b165e2630` |
| 3a after frames 3, 1, 2 (another order of frames) | yes |  | `7ea77a802ca5aac5c8a296cedba201f9edaf98a6154219d576dec20b165e2630` |
| 3b bands from bottom to top | yes |  | `7ea77a802ca5aac5c8a296cedba201f9edaf98a6154219d576dec20b165e2630` |
| 4 in 50 submissions of bands of 64 rows | yes |  | `7ea77a802ca5aac5c8a296cedba201f9edaf98a6154219d576dec20b165e2630` |
| 4b cut by time, two submissions waiting | yes |  | `7ea77a802ca5aac5c8a296cedba201f9edaf98a6154219d576dec20b165e2630` |
| 5 acceleration structures (and device) made anew | yes |  | `7ea77a802ca5aac5c8a296cedba201f9edaf98a6154219d576dec20b165e2630` |
| extra: time samples summed in reverse | **no** | 1,785,755, 0, 2.38e-07 | `111654e9e2ad4414f83e5cf2e917fb262567a12b490be98dad23131caa7a559d` |
| extra: fast trace build | yes |  | `7ea77a802ca5aac5c8a296cedba201f9edaf98a6154219d576dec20b165e2630` |
| extra: refit within the frame | **no** | 3, 1, 0.0191 | `c28cec64f1bf73f717bd2e1424f1178e81c1f65a4743236541144c977f460dad` |
| extra: mesh instead of instances | **no** | 459,671, 186, 0.146 | `711a7236a4e4eea801d3f79b5096fb51dfa9353e6b5862db03a49bcecccf0d63` |
| extra: ray tracing pipeline | **no** | 1,328,690, 160, 0.144 | `c8e88ad67218cb902e04eef0fbe4714c649db9615327e419917cdc4eb2e4a1a9` |
| extra: GLSL instead of Slang | yes |  | `7ea77a802ca5aac5c8a296cedba201f9edaf98a6154219d576dec20b165e2630` |
| extra: compute queue | yes |  | `7ea77a802ca5aac5c8a296cedba201f9edaf98a6154219d576dec20b165e2630` |
| extra: refit against refit, new device, after another frame | yes |  | `c28cec64f1bf73f717bd2e1424f1178e81c1f65a4743236541144c977f460dad` |
<!-- /same -->

**Decision: the engine promises bit-identical frames**, whichever process, order or slicing draws them, for the same shader binary, driver and card. All five cases hold for both sizes. Conditions the contracts must carry:
- **Sum time samples in a fixed order.** Reversed, 1.8 million pixels differ in the last bit. Frames split over processes must not split the time samples of one frame, or must add them in a fixed order.
- **Points that several threads add to one pixel are summed as whole numbers** (question 9), never as floats.
- **Building and tracing choices belong to the picture's identity.** Mesh instead of instances, or the pipeline instead of the query, changes 90 to 190 pixels by more than 1/255. Refit equals rebuild at 3,000 boxes and differs in 3 pixels at 100,000, yet repeats itself exactly, also on a new device after another frame.
- A regression test against references needs a small tolerance for driver updates; a repeat on one machine needs none.

**What would change it:** a pass that depends on the previous frame, or on timing.

Not measured: another driver or card.

## 9. Very many pieces and dust

### a. Pieces

90 % of the pieces count as landed. "Rebuilt with the rest" is question 2's way. The others build the landed pieces once: as instances in a second top level structure (one more query per ray), or as one triangle mesh that is a single instance in the first.

<!-- pieces -->
| Boxes | 90 % landed are | Move, ms per sample | Build, ms per sample | Trace, ms per sample | Frame of 8 samples, GPU ms | Built once, ms | Structures, MB | Scratch while drawing, MB |
|---|---|---|---|---|---|---|---|---|
| 100,000 | rebuilt with the rest | 0.040 / 0.041 | 0.272 / 0.586 | 0.625 / 1.017 | 7.52 / 10.86 |  | 17 | 8 |
| 100,000 | in a second structure | 0.006 / 0.007 | 0.149 / 0.173 | 0.636 / 1.042 | 6.36 / 9.67 | 0.3 | 29 | 1 |
| 100,000 | one mesh in the first | 0.007 / 0.007 | 0.151 / 0.153 | 0.632 / 1.036 | 6.33 / 9.59 | 5.1 | 77 | 1 |
| 300,000 | rebuilt with the rest | 0.054 / 0.123 | 0.631 / 1.081 | 0.585 / 0.929 | 10.31 / 14.49 |  | 52 | 24 |
| 300,000 | in a second structure | 0.017 / 0.018 | 0.230 / 0.251 | 0.622 / 1.107 | 7.02 / 11.04 | 0.9 | 84 | 2 |
| 300,000 | one mesh in the first | 0.017 / 0.018 | 0.231 / 0.254 | 0.629 / 1.112 | 7.05 / 11.38 | 33.6 | 232 | 2 |
| 1,000,000 | rebuilt with the rest | 0.150 / 0.386 | 1.746 / 2.190 | 0.288 / 0.321 | 17.74 / 22.19 |  | 173 | 79 |
| 1,000,000 | in a second structure | 0.040 / 0.040 | 0.273 / 0.669 | 0.358 / 0.714 | 5.42 / 8.76 | 2.3 | 205 | 8 |
| 1,000,000 | one mesh in the first | 0.040 / 0.041 | 0.273 / 0.327 | 0.350 / 0.742 | 5.33 / 8.71 | 121.1 | 773 | 8 |
<!-- /pieces -->

**Decision: up to a million scripted pieces are allowed. Landed pieces go into a second top level structure that is rebuilt only when pieces join it.** Up to a million there is no count from which 16 time samples stop being practical: a million rebuilt every time costs 1.9 ms per time sample for moving and building, about 30 ms per frame of 16, and 250 MB for structure and scratch. With 90 % landed it is 0.3 ms, about 5 ms per frame. One mesh traces no faster, needs 773 instead of 205 MB, and 121 instead of 2.3 ms to build.

At a time when all have landed, the three ways show the same castle apart from at most 53 pixels that differ by more than 1/255; the choice belongs to the picture's identity here too.

What is landed must follow from film time alone: sort pieces by arrival, and the landed ones are the first so many. That sorting is not in the probe, which simply declares the first 90 % landed.

The tracing times fall with the count because near stones cover the view. They are not a promise for other views. Not measured: more than a million, several shapes, and a strike that lands pieces in every frame, so that the second structure is rebuilt often (2.3 ms for 900,000).

### b and c. Dust: 100,000 flying stones and 2,000,000 lit points

Points are a pure function of film time, 0.4 to 1.1 pixels across, moved for every time sample (that gives the motion blur). Each is lit once per frame with one shadow ray against stones and rock. `splat`: drawn in a compute shader against the depth of the same time sample, its light shared out to four pixels. `accel`: 2 million procedural spheres, rebuilt for every time sample. All in ms per frame:

<!-- dust -->
| Time samples | Dust | move | build | trace | dust light | dust move | dust build | dust splat | dust add | Frame, GPU ms | Dust memory, MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | none | 0.32 / 0.32 | 2.17 / 2.89 | 4.98 / 8.36 |  |  |  |  |  | 7.49 / 10.99 | 0 |
| 8 | splat | 0.32 / 0.32 | 2.20 / 4.86 | 5.04 / 8.27 | 0.33 / 0.35 |  |  | 0.76 / 0.77 | 0.04 / 0.05 | 8.71 / 12.21 | 41 |
| 8 | accel | 0.32 / 0.33 | 2.24 / 2.44 | 11.88 / 15.76 | 0.37 / 0.39 | 0.44 / 0.44 | 22.35 / 23.00 |  |  | 38.14 / 38.67 | 292 |
| 16 | none | 0.63 / 0.64 | 4.34 / 7.02 | 9.73 / 13.41 |  |  |  |  |  | 14.98 / 18.50 | 0 |
| 16 | splat | 0.64 / 0.64 | 4.40 / 7.55 | 10.02 / 16.51 | 0.33 / 0.62 |  |  | 1.53 / 2.04 | 0.04 / 0.04 | 17.78 / 23.37 | 41 |
| 16 | accel | 0.65 / 0.66 | 4.49 / 4.78 | 28.39 / 48.27 | 0.37 / 0.39 | 0.88 / 0.89 | 42.60 / 45.83 |  |  | 77.35 / 97.30 | 292 |
<!-- /dust -->

<!-- looks -->
| Time samples | Dust | Mean brightness | Noise: RMS between two seeds | Error: RMS against 128 samples |
|---|---|---|---|---|
| 8 | none | 0.1337 | 0.0263 | 0.0210 |
| 8 | splat | 0.1560 | 0.0263 | 0.0220 |
| 8 | accel | 0.1545 | 0.0563 | 0.0423 |
| 16 | none | 0.1337 | 0.0186 | 0.0145 |
| 16 | splat | 0.1560 | 0.0186 | 0.0148 |
| 16 | accel | 0.1545 | 0.0399 | 0.0303 |
<!-- /looks -->

![Hard case, 16 time samples, splats](../probes/results/dust_splat_16.png)

(The same with points in the ray structure: `probes/results/dust_accel_16.png`.)

**Decision: splats.** They add 1.2 ms to a frame of 8 time samples and 2.8 ms to one of 16; the ray structure adds 31 and 62 ms and 290 MB. The mean brightness of the whole picture agrees within 1 %. Of the light the dust itself adds, the splats give 7 % more, because they do not cover what is behind them. The sum in whole numbers is bit-identical when drawn twice.

| | Splats lose | The ray structure loses |
|---|---|---|
| Hiding | nothing seen; a point is tested per pixel, not per part of a pixel | nothing |
| Reflections | **the dust is missing in the water** | right |
| Glass | missing behind refraction | right |
| Flicker | none added: noise as without dust | **twice the noise of the frame**: a ray finds a grain smaller than a pixel only by luck, differently in every frame |
| Fog | dims each point by its distance, right for even fog; uneven fog needs a lookup along the way | the same |
| Overlap | points only add light, they never cover what is behind; fine while they are small | right |
| Large points near the camera | need a real footprint, four pixels are not enough | right |

For dark water, a second splat pass through the mirrored camera would bring the dust back into the reflection. **Not measured.** Also not measured: dust in uneven fog, depth of field, fast sparks (with 8 time samples they would show as 8 dots; they need drawing as short lines), and refitting the dust's structure.

**What would change it:** a shot in which glass or strongly curved mirrors must show dust. For that shot a few ten thousand larger points can go into the structure.

## 10. Pieces that are no boxes

Measured on 25 December 2026 on the same card, alone (`card.py alone`), with `cargo run --release -p rendom-geometry --example shapes -- cost` and `-- mason`. 1080x1920, one camera ray for each pixel, one shadow ray for each lit hit. Everything moves, so it is placed and built anew each time. Each row was measured in two separate rounds, 30 repeats each after 6 s of warm-up, and the number is the mean of the two medians. Rows whose medians were more than 3 % apart got a third (with the other surfaces of the same pieces); there the number is the middle one, and the brackets hold the smallest and the largest. The shapes are broken blocks with 8 to 13 faces; boxes and shapes stand in the same places. The camera stands farther away for 100,000 pieces than for 3,000, so compare only within one count.

`plain`: sharp faces. `edges`: with bevels, a real plane for each edge. `slate`: with the relief, bevels and chips of slate. A box has bevels only as part of its relief, so it has no line `edges`.

| Pieces | What | Surface | Place, ms | Build, ms | Trace, ms | Shadow, ms | Structures, MB | Shapes, MB |
|---|---|---|---|---|---|---|---|---|
| 3,000 | boxes | plain | 0.004 | 0.119 | 0.58 (0.56-0.59) | 0.10 (0.10-0.12) | 1.54 | 0.00 |
| 3,000 | boxes | slate | 0.004 | 0.120 | 6.76 (5.22-6.81) | 2.21 (2.20-2.77) | 1.54 | 0.00 |
| 3,000 | 1 shape | plain | 0.004 | 0.118 | 0.54 | 0.21 | 1.54 | 0.01 |
| 3,000 | 1 shape | edges | 0.004 | 0.119 | 1.20 | 0.44 | 1.54 | 0.01 |
| 3,000 | 1 shape | slate | 0.004 | 0.119 | 8.90 (8.90-10.52) | 4.53 (4.52-5.13) | 1.54 | 0.01 |
| 3,000 | 100 shapes | plain | 0.004 | 0.120 | 0.57 (0.57-3.03) | 0.22 (0.22-1.13) | 1.54 | 0.15 |
| 3,000 | 100 shapes | edges | 0.004 | 0.120 | 1.33 (1.33-1.95) | 0.47 (0.47-0.69) | 1.54 | 0.15 |
| 3,000 | 100 shapes | slate | 0.004 | 0.119 | 9.09 (9.05-10.42) | 4.28 (4.25-5.09) | 1.54 | 0.15 |
| 3,000 | 3,000 shapes | plain | 0.004 | 0.119 | 0.58 | 0.22 | 1.54 | 4.07 |
| 3,000 | 3,000 shapes | edges | 0.004 | 0.119 | 1.37 | 0.49 | 1.54 | 4.07 |
| 3,000 | 3,000 shapes | slate | 0.004 | 0.119 | 9.03 (9.03-9.71) | 4.34 | 1.54 | 4.07 |
| 100,000 | boxes | plain | 0.023 | 0.251 | 0.54 (0.43-0.54) | 0.10 (0.10-0.11) | 51.16 | 0.00 |
| 100,000 | boxes | slate | 0.021 | 0.253 | 1.64 (1.25-2.08) | 0.97 (0.90-1.59) | 51.16 | 0.00 |
| 100,000 | 1 shape | plain | 0.022 | 0.254 | 0.66 | 0.24 | 51.16 | 0.40 |
| 100,000 | 1 shape | edges | 0.022 | 0.254 | 1.13 | 0.40 | 51.16 | 0.40 |
| 100,000 | 1 shape | slate | 0.021 | 0.255 | 2.97 | 1.11 | 51.16 | 0.40 |
| 100,000 | 100 shapes | plain | 0.022 | 0.254 | 0.69 | 0.26 | 51.16 | 0.53 |
| 100,000 | 100 shapes | edges | 0.022 | 0.255 | 1.28 | 0.46 | 51.16 | 0.53 |
| 100,000 | 100 shapes | slate | 0.021 | 0.255 | 3.40 | 1.26 | 51.16 | 0.53 |
| 100,000 | 3,000 shapes | plain | 0.022 | 0.254 | 0.70 | 0.26 | 51.16 | 4.46 |
| 100,000 | 3,000 shapes | edges | 0.022 | 0.254 | 1.30 | 0.49 | 51.16 | 4.46 |
| 100,000 | 3,000 shapes | slate | 0.022 | 0.254 | 3.45 | 1.29 | 51.16 | 4.46 |

30,000 stones of a mason (wedge, ring, voussoir, corbel, slate and the stones of a pointed window) beside the same number of boxes:

| Pieces | What | Surface | Place, ms | Build, ms | Trace, ms | Shadow, ms | Structures, MB | Shapes, MB |
|---|---|---|---|---|---|---|---|---|
| 30,000 | boxes | plain | 0.009 | 0.165 | 0.57 (0.50-0.57) | 0.10 (0.10-0.13) | 15.35 | 0.00 |
| 30,000 | boxes | slate | 0.008 | 0.165 | 4.97 (4.92-8.36) | 1.89 | 15.35 | 0.00 |
| 30,000 | mason's stones | plain | 0.008 | 0.165 | 0.63 | 0.20 | 15.35 | 0.13 |
| 30,000 | mason's stones | edges | 0.008 | 0.165 | 1.22 | 0.46 | 15.35 | 0.13 |
| 30,000 | mason's stones | slate | 0.008 | 0.165 | 3.80 | 1.31 | 15.35 | 0.13 |

**What it says**

- **The number of different shapes hardly counts.** From 1 shape to 3,000, sharp or bevelled pieces take at most a sixth longer to trace; rough ones the same at 3,000 pieces and a sixth longer at 100,000. Each shape needs about 1.3 kB, and each piece 4 bytes for its number. Building and the ray structures stay as they are for boxes.
- **The surface counts.** Real bevels double the trace of a sharp shape, from about 0.6 to 1.3 ms. Relief costs most, and it does for boxes, too.
- **Rough shapes against rough boxes:** at 3,000 pieces close up about 1.3 times the trace and twice the shadow, at 100,000 about twice the trace and 1.2 times the shadow. 30,000 stones of a mason were not slower than the boxes in any round.

**Recommendation.** A film may use as many different shapes as it likes, up to one for each of some thousand pieces; 3,000 are measured, 4 MB. What a film should mind is how many pieces with relief stand close to the camera, not how many kinds of them there are. Nobody has to choose the relief by distance: the engine leaves out what is finer than a pixel (`docs/ARCHITECTURE.md`, section 8).

**How sure this is.** Rows without brackets agreed within 3 %. The others did not, boxes with relief most of all, up to 1.7 times apart. In one run (100 shapes, plain and with edges, second round) the log shows the card in a lower power state, with half the memory clock, and it took up to five times as long; for the rest no cause was found. So factors between boxes and shapes are rough, and no decision should hang on a difference below a half there. The third value of the 30,000 boxes comes from an earlier run of the same day, alone on the card as well, with the program of one commit before. The first five kinds of the third round belong to a round that was stopped after them; the row it was stopped in was thrown away and had agreed before.

Before the engine decided by the size of a pixel, 30,000 rough stones of a mason took 8.5 ms to trace and 4.6 ms for the shadows, 100,000 rough shapes 5.0 and 3.1 ms, measured once each.

## 11. The start of a film

`Renderer::new` for a small film without shaders of its own (49 passes) and with three (50 passes), then one frame of 36 x 64. Test `rendom-render/tests/start.rs`; `EACH=1` lists every pass. Rough: other work ran on the machine. Seconds:

| | Start before | of it Slang | of it pipelines | Start now | of it Slang | of it pipelines |
|---|---|---|---|---|---|---|
| Nothing in any cache | 6.8 | 5.5 | 1.2 | 9.8 | 5.3 | 4.4 |
| The same film again **in a new folder** | 5.7 to 8.5 | 5.6 to 8.2 | 0.03 to 0.22 | **0.11 to 0.24** | 0.06 to 0.09 | 0.02 to 0.13 |
| With shaders of its own, in a new folder | 5.9 to 7.8 | 5.7 to 7.7 | 0.03 to 0.13 | 0.7 to 2.0 | 0.6 to 1.9 | 0.03 to 0.13 |

- **It was the folder and not the pipelines.** The key of a compiled shader held the path of every folder that is searched, the film's among them. So each film in a new folder compiled the whole engine again, and so did every test in a temporary one. Now a folder on the disk counts by its place in the list. Files that were looked for in vain are looked for again in the new folder.
- Shaders of the film itself are still compiled once for each folder: the pass names them with their full path, so that an error does.
- The pipelines of the driver were on the disk already, one file for each hash of a shader. A second store of them in memory would save 0.02 to 0.13 s of a start, so there is none. Such a file now begins with a digest: a damaged one is made anew and never reaches the driver.
- The first row has more time in the pipelines now. Nothing in the engine explains it; the driver keeps a cache of its own that `RENDOM_CACHE` does not empty, and it may have known more of them in the earlier run. Not examined.

## 12. Copies of a model

Measured on 25 December 2026, alone on the card (`card.py alone`), quality `final` (1080x1920, 32 samples), median of five frames after two for warming up, with `cargo run --release -p rendom-render --example pass_cost -- SCENE TIME FRAME 5`. "Room" is what the process holds on the card more than before the film; about 519 MB of it belong to any film.

| Scene | Scene and tables | Read, s | Set up, s | Room for the film, MB | with its frames, MB | Trace, ms | Shadow, ms | Frame, ms |
|---|---|---|---|---|---|---|---|---|
| beat04, 91,303 blades as pieces, `main` before the copies | 22 MB of grass | 0.08 | 0.32 | 681 | 1,795 | 416 | 398 | 1,155 |
| the same with the copies built in | 22 MB | 0.08 | 0.32 | 681 | 1,795 | 412 | 396 | 1,149 |
| as many blades in 3,043 tufts from three models of 30 | 0.4 MB | 0.04 | 0.19 | 671 | 1,755 | 418 | 400 | 1,159 |
| the same blades, each object one model with one copy | 12 MB | 0.19 | 0.31 | **803** | 1,883 | 419 | 405 | 1,166 |
| a meadow, 1,023,318 boxes as pieces | 250 MB | 2.18 | 1.58 | 631 | 1,905 | 59.9 | 15.3 | 192 |
| the same as 10,100 upright copies | 1.0 MB | 0.02 | 0.05 | 519 | 1,425 | 70.6 | 14.2 | 196 |
| 10,100 copies that also lean | 1.2 MB | 0.02 | 0.05 | 519 | 1,423 | 70.2 | 14.2 | 196 |
| a million blades of three boxes each, 30,600 copies | 3.6 MB | 0.06 | 0.08 | 522 | 1,436 | 91.0 | 18.3 | 221 |

- **Copies are for size, not for speed.** A million boxes take 480 MB less and are read a hundred times faster; the trace costs 18 % more, because a ray that enters a copy has twelve triangles for each box in place of one instance. For the whole frame that is 2 %.
- **A model that is copied once is dear:** about 1.3 kB for each body, where a piece takes 0.1 kB, and 0.5 kB with the buffers of a frame. So a model pays from about three copies on.
- Films without copies are as fast as before: the four frames of the race are within 1.2 % either way over two runs of each, and bit for bit the same, as are the frames 48, 96 and 112 of the tower.
- The first million is drawn with the ground of an older `make_meadow.py`, wider than the field; it is the same in all four rows.

**The simpler tuft for far away, and wind** (26 December 2026, `a995d2b`, alone on the card, three frames, twice in turned order; both values):

| Scene | Trace, ms | Shadow, ms | Frame, ms |
|---|---|---|---|
| a million blades in 30,600 full tufts | 90.1 / 91.1 | 18.4 / 18.4 | 219 / 221 |
| every tuft with a quarter of its bodies, near ones too | 70.6 / 71.1 | 14.8 / 14.8 | 195 / 197 |
| every tuft with an eighth of them | 63.3 / 63.1 | 13.2 / 13.3 | 186 / 187 |
| the meadow of 5,000 copies, calm | 61.6 / 62.0 | 13.1 / 13.3 | 184.5 / 186.1 |
| the same in the wind | 61.9 / 62.4 | 13.2 / 13.5 | 189.7 / 191.1 |

- **No simpler tufts for far away.** Even if all of them were simple, the near ones too, a frame would win 15 % at most. With full ones near by it is less, and each change from one to the other is a chance to flicker.
- **Wind costs 5 ms a frame** (3 %) for 5,000 copies: 4.2 ms of it is the structure over the copies, built anew for each of the 32 samples, which a calm meadow needs once.
- The same day beat04 took 1,153 / 1,156 ms as pieces and 1,163 / 1,170 ms in tufts, beat12, where nothing repeats, 862 / 857 ms.

**What would change it:** models that are compacted after they are built would take less; not tried. Not measured: copies that all move at once, and models of more than 31,000 bodies.

## 13. Meshes of triangles

Measured on 26 December 2026 with `a995d2b`, alone on the card (`card.py alone`), quality `final` (1080x1920, 32 samples), median of three frames after two for warming up, every scene twice in turned order; both values stand there; times to set up are those of the second turn. "Room" as in section 12; about 517 MB of it belong to any film.

| Scene | Read and set up, s | Room for the film, MB | Trace, ms | Shadow, ms | Frame, ms |
|---|---|---|---|---|---|
| one urn of 1,000,000 triangles | 0.21 | 562 | 45.6 / 47.0 | 13.0 / 13.2 | 188 / 194 |
| the same, structure not compacted | 0.23 | 646 | 46.1 / 45.7 | 12.8 / 12.8 | 188 / 189 |
| 1,003,302 small boxes on the same skin | 2.8 | 629 | 68.2 / 68.2 | 13.2 / 13.0 | 216 / 217 |
| 1,000 copies of an urn of 172,800 triangles | 0.09 | 526 | 54.9 / 55.6 | 12.6 / 12.7 | 185 / 187 |
| of 10,800 | 0.04 | 518 | 53.3 / 52.4 | 10.9 / 10.6 | 186 / 180 |
| of 720 | 0.05 | 517 | 50.8 / 51.0 | 10.2 / 10.0 | 178 / 179 |
| as 1,000 boxes | 0.03 | 517 | 52.0 / 51.8 | 9.4 / 9.4 | 174 / 175 |

- **A million triangles are lighter than a million boxes:** 45 MB instead of 112, and the trace takes two thirds of the time. By trace and shadow together 3.6 thousand million rays a second against 2.6 (213 million rays a frame, reflections and shadows counted in). The pictures are not the same: the boxes leave gaps, and rays go on through them.
- **Copies store a mesh once:** 1,000 urns of 172,800 triangles take 9 MB more than 1,000 boxes.
- **No simpler levels for far away.** If every urn had 720 triangles, near ones too, a frame would win 4 %.
- **Films without meshes** cost what they did: tower, frame 96, 811 / 809 ms before the merge (`bb718a9`) and 806 / 811 after it (`eb2f8a7`), pixels the same.

What each optimisation gives:

| Optimisation | Gain |
|---|---|
| Structure compacted after building | 84 of 129 MB for a million triangles; no time |
| Normals in 4 bytes instead of 12, colours in 4 instead of 16 | 8 and 12 bytes a corner, by the size of the records; time not measured |
| Cut-outs: only triangles with an edge in them are asked for each ray, the others sorted out when the file is read | a model marked as cut out though nothing is (1,000 urns, trace and shadow): 67.8 / 67.5 instead of 73.7 / 74.2 ms, a frame 3 % less. Bushes of leaf cards, where every triangle has an edge: nothing |

**A named shape, as its function and as triangles.** A rock of 2 m, `rendom bake form` with cells of 2 cm: 31,932 triangles in 2.6 s, once, on a shared card. The surface is 0.05 mm off in the mean and 3.4 mm at most. All rocks here share one file; different ones take a file each.

| Rocks | Function: trace, shadow, frame, ms | Triangles: trace, shadow, frame, ms |
|---|---|---|
| 1 | 119 / 120, 42 / 42, 267 / 270 | 54 / 53, 9.6 / 9.6, 169 / 170 |
| 60 | 330 / 330, 94 / 94, 537 / 538 | 50 / 50, 10.7 / 10.7, 174 / 174 |
| 300 | 596 / 597, 142 / 142, 866 / 867 | 49 / 50, 11.6 / 11.8, 189 / 190 |

- **Default: bake, from the first one on,** whatever keeps its form, also if it moves or is copied. The function stays for a form that changes in every frame and for one looked at while its values are being tried.

## The card before and after

Each series logs the load right before it (`probes/results/log.txt`, times in UTC): usually 30 to 45 % at an idle clock of 345 MHz and 70 W, which is about 10 % at full clock. The series began when another render had ended; the runner waited for it.

The card's own state (RTX 4090, driver 617.42, 24,564 MiB): the list of the programs that were open is left out.

## The race for speed

Judged by Argus (`tools/bench/bench.py`) under `../art-engine-refs/bench/RULES.md`.
Frozen test film: `../art-engine-refs/bench/film`, quality `final` (1080x1920, 32 samples baseline), warm `gpu_ms` median of 5 alone on the card (`card.py alone`, turns under 60 s, never while `film-renders.txt` exists).
References: 1,024 samples (16-bit sRGB PNG + half-float linear EXR) of all four frames and their right neighbours, stored outside the repository at `../art-engine-refs/bench/refs/`.

| Round | Side | Commit | Idea | beat03 10.0s (240f) ms | beat03 13.7s (329f) ms | beat06b 31.0s (744f) ms | beat12 66.0s (1584f) ms | Sum ms (vs base) | Worst RMS sRGB / lin | Worst neighbour sRGB | Bit-same (alone/row/order/resume) | Bake (ms / MB / payback) | Verdict | Notes / why failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | main | `3051586` | baseline (32 samples, start of race) | 903.3 | 910.0 | 2351.2 | 1978.1 | **6142.6** (baseline) | 0.01818 / 0.01319 | 0.02963 | yes | - | BASELINE | Repeatability vs run 2: 1.80% / 0.04% / 0.07% / 0.38% (sum 0.11%) |
| 1-3+fog | main (`focus=0`) | `0cf81ab` | Euclid R1+R2+R3+R5 + Caravaggio clusters+fog + precise arithmetic (`focus=0`) | 593.3 | 610.1 | 1161.0 | 870.1 | **3234.4** (-47.3%) | 0.01821 / 0.01322 | 0.02957 | yes | - | strict rule failed, accepted by Lovelace | Huge speed gain (-47.3%, bit-same PASS), but `beat06b` sRGB/lin RMS +0.14%/+0.98% & `beat12` +0.27%/+0.28% vs `3051586` (fog-step bias ~0.05/255) |
| 1-3+focus | main (`focus=1`) | `0cf81ab` | same `0cf81ab` with `finish.focus=1` (22 planned rounds) | 445.6 | 451.0 | 1069.5 | 737.9 | **2704.0** (-56.0%) | 0.01525 / 0.01211 | 0.02847 | yes | - | **PASS** | Faster on all 4 (-50% to -63%), lower sRGB & lin RMS and calmer neighbours on all 4 vs `3051586`; bit-same PASS; 4 adv frames -14%..-54% |
| 4 | COMPUTE LESS | `f3aa151` | Caravaggio `focus=1, soften=1` (18 rounds, flake-safe matte smoothing) | 381.7 | 378.9 | 867.2 | 602.4 | **2230.1** (-63.7%) | 0.01694 / 0.01289 | 0.02810 | yes | - | **PASS** | Beats `3051586` on every frame in time, sRGB/lin RMS, neighbours & dots; slight dark-40% uptick on `beat06b` (`0.00625->0.00648`) |
| 5a | COMPUTE LESS | `0c758cd` | Caravaggio `focus=1, soften=1, calm_water=1` (`afe2d22`, pre-flicker fix) | 386.7 | 382.8 | 865.4 | 603.5 | **2238.4** (-63.6%) | 0.01405 / 0.01200 | 0.02636 | yes | - | SUPERSEDED | Superseded by `6114a6f` / `ab566aa` (calm-water square/flicker fix) |
| 5b | main (`f1s1c1`) | `c45f71a` | `focus=1, soften=1, calm_water=1` with `6114a6f` (`ab566aa`) soft calm water | 387.7 | 394.7 | 909.7 | 606.8 | **2298.8** (-62.6%) | 0.01405 / 0.01200 | 0.02636 | yes | - | **PASS** | Clean sweep vs `3051586` and `focus=0`: -62.6% time (-28.9% vs `focus=0`), -16%..-23% sRGB RMS, -9%..-18% lin RMS, -19%..-34% dark-40% RMS, calmer neighbours, fewer single dots, `beat05 602f` flake OK, 4 adv frames clean at 200% |
| 6 (open) | COMPUTE LESS | `3f67b5b` | `wip/euclid-round4-shade` (sub-pixel facets become shade) | - | - | - | - | - | - | - | - | - | built, not judged | built, not judged: flicker at the slab edge in beat03 is known, goes to AE-60 |

### Final default comparison (`3051586` start vs `0cf81ab focus=0` vs `c45f71a focus=1, soften=1, calm_water=1`)

| Frame | Start `3051586` ms | `focus=0` ms | `f1+s1+c1` ms (vs start / vs `f0`) | sRGB RMS (start -> f0 -> f1s1c1) | Lin RMS (start -> f0 -> f1s1c1) | Neighbour sRGB (start -> f0 -> f1s1c1) | Single bright dots (start -> f0 -> f1s1c1) | Dark-40% RMS (start -> f1s1c1) |
|---|---|---|---|---|---|---|---|---|
| beat03_10s (240f) | 903.3 | 593.3 | **387.7** (-57.1% / -34.7%) | 0.00983 -> 0.00971 -> **0.00767** | 0.00550 -> 0.00547 -> **0.00452** | 0.01845 -> 0.01824 -> **0.01506** | 1921 -> 1924 -> **1828** | 0.01015 -> **0.00712** |
| beat03_13_7s (329f) | 910.0 | 610.1 | **394.7** (-56.6% / -35.3%) | 0.01060 -> 0.01046 -> **0.00866** | 0.00669 -> 0.00666 -> **0.00585** | 0.01935 -> 0.01910 -> **0.01616** | 4250 -> 4240 -> **4089** | 0.01057 -> **0.00785** |
| beat06b_31s (744f) | 2351.2 | 1161.0 | **909.7** (-61.3% / -21.6%) | 0.01818 -> 0.01821 -> **0.01405** | 0.00953 -> 0.00962 -> **0.00812** | 0.02688 -> 0.02690 -> **0.02086** | 4402 -> 4393 -> **4174** | 0.00625 -> **0.00414** |
| beat12_66s (1584f) | 1978.1 | 870.1 | **606.8** (-69.3% / -30.3%) | 0.01365 -> 0.01369 -> **0.01145** | 0.01319 -> 0.01322 -> **0.01200** | 0.02963 -> 0.02957 -> **0.02636** | 5043 -> 5014 -> **4765** | 0.01384 -> **0.01119** |
| **SUM** | **6142.6** | **3234.4** | **2298.8 (-62.6% / -28.9%)** | | | | | |

### Harness validation (deliberate faults on `3051586`, `tools/bench/fault_test.py`)

| Deliberate fault | Exit code | Caught? | Failing checks |
|---|---|---|---|
| `one_sample_less` (`final` = 31 instead of 32 samples) | 2 | yes | Higher sRGB RMS, linear RMS, neighbour sRGB & neighbour linear on all 4 frames |
| `shadow_left_out` (key/rim shadow forced lit in `light.slang`) | 2 | yes | Large sRGB RMS (`0.026..0.080`) and linear RMS (`0.014..0.110`) jump on all 4 frames |
| `noise_from_prev_frame` (prior-frame state leaked in `Renderer`) | 2 | yes | `determinism failed on beat03_13_7s` (`row=False, row_nb=False, coarse=False`) |
| `film-renders.txt` active | 4 | yes | Refuses immediately before any GPU call (verified in unit test & live film renders) |

### Round 0 baseline detail (`3051586`, 32 samples vs 1,024-sample references)

| Frame | gpu_ms med (min..max, spread) | Run 2 med (diff %) | Top passes (% share) | Err sRGB RMS | Err Lin RMS | Neighbour sRGB | Neighbour Lin | Worst patch (x%, y%) |
|---|---|---|---|---|---|---|---|---|
| beat03_10s (240f) | 903.27 (901.55..904.94, 0.4%) | 919.81 (1.80%) | trace 26.7%, air 21.0%, shadow 19.9%, ask 16.1% | 0.009834 | 0.005500 | 0.018450 | 0.009088 | (65.9%, 89.2%) rms=0.02715 |
| beat03_13_7s (329f) | 909.98 (899.89..1422.60, 57.4%) | 909.59 (0.04%) | trace 26.5%, air 21.6%, shadow 18.2%, ask 16.4% | 0.010604 | 0.006686 | 0.019351 | 0.014357 | (65.6%, 89.2%) rms=0.02603 |
| beat06b_31s (744f) | 2351.20 (2343.99..2357.98, 0.6%) | 2349.45 (0.07%) | shadow 28.8%, air 23.0%, trace 22.6%, ask 20.2% | 0.018181 | 0.009528 | 0.026880 | 0.014002 | (20.6%, 75.2%) rms=0.05308 |
| beat12_66s (1584f) | 1978.12 (1972.23..1980.64, 0.4%) | 1970.65 (0.38%) | air 41.0%, ask 37.9%, shadow 7.1%, trace 6.2% | 0.013653 | 0.013185 | 0.029630 | 0.032241 | (57.3%, 70.9%) rms=0.03490 |
| **SUM** | **6142.57** | **6149.50 (0.11%)** | | | | | | |

### What `auto` gets wrong for good

One frame, 1080x1920: a stone tower before the moon, snow on dark roofs, windows mirrored in rippled water. Error against 1,024 samples of `exact`, rms of 255 in the finished picture. One frame only; the methods were not taken apart.

| | whole | sky and moon | walls and roofs | water |
|---|---|---|---|---|
| `exact`, 32 samples | 3.91 | 2.13 | 4.25 | 5.38 |
| `auto`, 32 samples | **3.45** | 2.23 | **3.77** | **4.51** |
| `exact`, 128 samples | 1.92 | 1.04 | 2.07 | 2.66 |
| `auto`, 128 samples | 2.84 | 2.06 | 3.59 | 3.25 |

With 128 samples `auto` is worse, so part of its error does not go away. Where it sits, smoothed over 3 pixels:

- **Streaks of windows in water:** up to 8.5 of 255 too bright beside a streak, the same with 32 and 128 samples. Enlarged three times one does not find it; at 32 samples `auto` looks nearer to the reference than `exact`.
- **Small patches of snow on dark roofs:** 1.4, 1.9 and 2.8 of 255 too dark in red, green and blue (their mean colour is 25, 35, 51), so a little greyer, and their inner relief is flattened. This is the one place that one sees, enlarged three times and side by side. `soften` is the likely cause, not proven. All the same their error at 32 samples is 5.1 with `auto` and 8.3 with `exact`.
- **Bright edges:** up to 10 of 255 at 128 samples, some of them right at 32. That is scatter: `focus` gives these places few samples.

Averaged over 8 pixels the five worst places of the picture with 128 samples are off by 2.1 of 255 at most. So: `auto` for films, `exact` for references.

### Streaks of windows in rough water

`calm_water` found only dots that stand alone. In rough water so many paths meet a window that none does, and the whole streak was grain, another one in each frame. Now each water pixel shares its light with those beside it, over a part of the blur the water has there anyway, 2 pixels (standard deviation) at most. Close to a thing, and in calm water, that is nothing.

This is `calm_water` above 1, in full at 2, which `speed auto` takes. Up to 1 only the dots are spread, and pictures are the same to the last bit as before there was more.

Error and change from frame to frame, rms of 255, final. References: `exact` with 1,024 samples, 512 for the large scene.

| | error before | error now | frame to frame before | now |
|---|---|---|---|---|
| streak of a window in rough water | 4.64 | **1.97** | 6.57 | **2.42** |
| all water of that frame | 2.27 | **1.04** | 3.40 | **1.68** |
| large scene with many windows, water | 5.22 | **2.70** | - | - |
| the same frame above the water | 2.24 | 2.23 | - | - |
| tower before the moon, rippled water | 4.51 | **3.43** | - | - |

Means of squares of 10x10 pixels change nearly as much as before (1.23 to 1.16 in the streak): the fine grain is gone, a faint slow boiling stays.

## Shapes by name against one common field, and tables of constants

RTX 4090, quiet card, `draft`, 1080 x 1920, medians of 6 frames in one process, three processes each by turns. The town of `examples/shapes`; "one field" is the same town written as one `film_distance`. The two rows with a star are 1 frame after 2 that do not count.

| shapes | at rest, by name | one field | moving, by name | one field |
|---|---|---|---|---|
| 1 | 54 ms | 51 ms | 55 ms | 52 ms |
| 60 | **174 ms** | 2,508 ms | **183 ms** | 2,976 ms |
| 300 | **240 ms** | 31,924 ms * | **264 ms** | 39,121 ms * |

One shape alone is 6 % dearer by name: its box has to be met first. From some on nothing else counts than that a ray asks only the shapes whose box it meets.

A `static const` table read by an index, one million places with 128 readings each: 64 bytes 0.14 ms in the program and 0.07 ms in a buffer, 1 kB 0.98 and 0.12 ms, 4 kB 4.4 and 0.21 ms (`uint4`). So tables from 1,024 bytes on lie in a buffer. A film gains only where the marching reads one at every step: twelve scenes whose authors keep what they have read show no difference above the scatter, while a recorded walk of 42 kB lost the card before and takes 0.25 s now (540 x 960, 4 samples).

## A picture old against new that differs, and nobody is at fault

One scene with a large distance function, `draft`, one moment, 540 x 960. Its function reads two `static const` tables of nine `float4`. Pixels that differ from the picture of the unchanged program:

| | `trace` as it is | `trace` written another way, same order of calls |
|---|---|---|
| tables as arrays | 0 | 41,212 |
| the same numbers as a `switch` | 33,872 | the same 33,872: both forms agree |

With such tables the driver lets the picture depend on how the shader is written, without them it does not. The difference is small: median 1 of 255, 310 pixels above 30, all along outlines and on one flying stone. Not the reason: `a * b + c` in one step, `lerp`, the division of the time, a wrong number out of the table. The reason is not known.

So when a scene differs old against new: look at it. A median of 1 along outlines in a scene that reads tables may come from this; faces that change, or a shift, do not.
