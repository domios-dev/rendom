# Speed Race Benchmark Harness (`tools/bench/`)

Standalone judging program for the RENDOM speed race (`C:/Developer/art-engine-refs/bench/RULES.md`).
Lives outside the engine crates and takes any built `rendom.exe`.

## Hard rules enforced

- Refuses to run any GPU work while `C:/Developer/art-engine-refs/film-renders.txt` exists (exit code 4).
- Routes all timing turns through `py C:/Developer/art-engine-refs/card.py alone` in short (<60 s) turns and all non-timing renders through `card.py use`.
- Captures `nvidia-smi` before and after every series.
- Never writes into `C:/Developer/art-engine-refs/bench/film` or the film of `--other-film` (`RENDOM_BENCH_FILM`).

## Commands

Use Python 3.12 (`python -B`, which has `numpy`, `cv2`, and `PIL`):

```powershell
# 1. Generate 1,024-sample references (PNG16 + linear EXR) outside the repo
python -B tools/bench/bench.py refs --rendom target/release/rendom.exe --refs-dir C:/Developer/art-engine-refs/bench/refs --resume

# 2. Measure a built rendom.exe (4 frozen test frames, median of 5 warm alone, pass shares,
#    RMS error in finished PNG and linear EXR, neighbour change, alone/row/coarse/resume determinism)
python -B tools/bench/bench.py measure --rendom target/release/rendom.exe --out-dir C:/Developer/art-engine-refs/bench/runs/main_r1 --label main_r1 --refs-dir C:/Developer/art-engine-refs/bench/refs

# 3. Check repeatability of two runs of the same build (must agree within 3%)
python -B tools/bench/bench.py repeatability run1/result.json run2/result.json

# 4. Score a contestant build against baseline
python -B tools/bench/bench.py measure --rendom path/to/rendom.exe --out-dir C:/Developer/art-engine-refs/bench/runs/r01 --label r01 --refs-dir C:/Developer/art-engine-refs/bench/refs --baseline C:/Developer/art-engine-refs/bench/runs/main_r1/result.json

# 5. Adversarial break-test frames from another film, which is only read + 200% worst-place crops
python -B tools/bench/bench.py break-test --rendom path/to/rendom.exe --baseline-exe target/release/rendom.exe --baseline-dir C:/Developer/art-engine-refs/bench/adv-baseline --out-dir C:/Developer/art-engine-refs/bench/runs/r01_adv --label r01

# 6. Format a Markdown table row for docs/measurements.md
python -B tools/bench/bench.py format-round result.json --round 1 --side COMPUTE_LESS --commit abc1234 --idea "short summary"

# 7. Run CPU-only self-tests
python -B -m unittest discover -s tools/bench/tests -v
```
