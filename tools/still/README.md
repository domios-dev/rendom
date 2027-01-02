# Fast flicker probe

Run from the repository root with Python 3.12, NumPy, Pillow, OpenCV, and FFmpeg. Pass a fixed RENDOM executable from the build under study. Use a fresh output directory when changing the build, frame count, or fixture. The capture resumes missing frames when the inputs are identical.

`--out` overrides `RENDOM_STILL_OUT`. With neither set, the tools use `still-out` beside `--scene` (which defaults to `./scene.json`). The scene path anchors the result directory. Capture still generates its four fixtures. The round-two command takes the baseline results with `--source` and defaults to writing a `round2` child there when no output is configured.

Rendering runs directly by default. To share a GPU with other processes, pass a compatible Python runner with `--card` or `RENDOM_STILL_CARD`. The argument takes precedence over the environment. The runner receives `use --wait 30 -- COMMAND …` for captures and `alone --wait 30 -- COMMAND …` for timing.

```powershell
$probe = './still-out'
$engine = 'rendom.exe' # Set this to the executable you want to measure.
$spool = "$probe/spool-bin"
New-Item -ItemType Directory -Force $spool
rustc -O tools/still/rgba_spool.rs -o "$spool/ffmpeg.exe"
python -B -m tools.still.capture --exe $engine --out $probe --frames 16 --raw-spool $spool
python -B -m tools.still.measure score --out $probe --frames 16
python -B -m tools.still.measure encode --out $probe --frames 16
python -B -m tools.still.measure comparison --out $probe
python -B -m tools.still.measure self-check
python -B -m tools.still.prove --exe $engine --out $probe --frames 16
```

On systems where executables are named without `.exe`, use `ffmpeg` as the spool binary name and the corresponding renderer executable name.

The example renders 48 frames per view and resolution in three independent 16-frame runs. The horizontal image shifts are 0.1, 0.25, and 0.5 output pixels per frame, with a vertical component of 28.5% so that horizontal features also cross sample locations. The wires add a small zoom whose effect at the horizontal edge is 15% of the horizontal step. The three speeds are encoded in ascending order, with metrics computed within each speed. Omit `--frames 16` to capture 48 frames per speed. Grain and bloom are disabled in all scenes to isolate raster, texture and highlight sampling.

The native frames use the standard Fast PNG path. Each reference uses a grid of off-axis views with the same projection at four times the original width and height. The tiles are bounded by 3840 × 2160 and combined by averaging disjoint 4 × 4 pixel footprints in linear display light. RENDOM's PNG integrity check rejects a perfectly flat sky tile. The optional private pipe adapter saves the bytes RENDOM would send to its video encoder and allows those tiles. The application-specific PATH is set only for the capture subprocess, and the temporary spool is discarded after an exact byte-count check. The score uses lossless frames. The MP4 review copies use ordinary H.264 and the side-by-side copies scale the two views to fit a conventional player. The individual Fast and reference MP4s retain the full native dimensions.

The reference is a finer spatial render of Fast. A screen-space effect whose coordinates are local to the render tile can differ at tile boundaries or use a different sampling pattern from an untiled render. In particular, the cutout raster path uses tile-local sample dithering. Brightness is computed after Fast's tone curve. The results characterize these cameras and scenes under these conditions.

## How to read the measurements

- **Blink patches** count an on–off–on event in a 4 × 4 screen patch. Its reference contrast must reach 0.014 in linear display luminance in all three frames and the weakest reference contrast must be at least 65% of the strongest. The candidate must retain at least 55% of corresponding reference contrast in each outside frame and drop to at most 28% in the middle frame. Multiple events are possible for one branch. The same detector counts returning edge or glint contrast in the leaves and wet floor. The eligible patch count is the denominator of the rate.
- **Excess luminance change** is the average positive part of `abs(Fast[t] - Fast[t-1]) - abs(reference[t] - reference[t-1])` in linear display luminance. Positive residuals from genuine moving edges can occur where raster coverage differs. Stable screen patches and frames adjacent to speed cuts are treated as specified above.
- Each CSV lists the origin of a 32 × 32 output tile, blink and eligible patch counts, and mean excess luminance for the pairs in that interval. Image borders use the actual available pixels. The summary includes the spatial mean absolute error against the reference as a guard against reducing flicker by erasing detail.

The repeat command recaptures the first twig case with a new renderer, checks the two reported metrics within 5%, checks same-pose pixels in a single-frame render and a sequence, and scores the stationary camera.

## Quiet-card timing

Timing compares native Fast with fractional twig coverage and the wet footprint-averaged normal. Add `--prepare-only` to generate the inputs without starting the render. Pass the GPU runner for measurements that require a quiet card. Direct timing is also available and is recorded as unguarded.

```powershell
python -B -m tools.still.timing --exe $engine --out $probe --card ./path/to/card.py
```

Each turn draws Fast, trial, trial, Fast with two warm-up frames followed by ten measured frames per batch. Results record 20 frame GPU measurements per variant, frame wall times as reported by RENDOM, process wall time per batch, and card snapshots and receipts. The twig probe uses already widened geometry, so runtime width selection still needs its own measurement.

## Follow-up coverage and wet-footprint trials

Use the original output as the frozen source of the cameras, native Fast frames, and 4× references. These commands create a separate review folder.

```powershell
$round = "$probe/round2"
python -B -m tools.still.round2 --exe $engine --source $probe --out $round
python -B -m tools.still.round2 --exe $engine --source $probe --out $round --leaf-ablation
python -B -m tools.still.round2 --exe $engine --source $probe --out $round --review
```

The line trials widen the thin twig tips and wire spans to at least 1.2 projected pixels at the nominal depth. The material stays the same. The raster version rounds the requested share of geometrically covered samples with a world-fixed phase, keeps at least one sample, and writes the visibility mask. The fractional version blends each lit sample with its underlying sky using the width ratio immediately before the existing linear MSAA resolve. This is equivalent to weighting against the sky at resolve. Overlapping foreground geometry would require the actual rear sample.

The wet-floor study has two diagnostics. The first integrates the procedural normal pattern across the two perspective footprint axes before lighting. The second keeps the same filtered normal direction and uses the shortened length of the averaged normal to adjust the roughness of Fast's normalized GGX lobe. The shader uses analytic sinc filtering of the sinusoids and a small-slope estimate of the length. The leaf ablation holds the 4× sampling grid fixed in one recorded tile and uses the mip level expected from the native raster footprint.

The review CSV gives the original metrics, relative mean brightness error in linear display luminance, and the same error over the lower half of the frame. It checks each speed independently for a one-third reduction in returning patches, spatial mean absolute error at or below Fast, and mean brightness within 5% of the reference. The scripts save standalone frame comparisons at the middle speed and strips from the same 4K tiles as the original review.
