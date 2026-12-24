"""All final series, one after the other, each with a line about the load of the card before it. JSON goes to results/."""
import json, subprocess, sys, time
from pathlib import Path
here = Path(__file__).parent; out = here / "results"; out.mkdir(exist_ok=True)
exe = here / "target/release/probes.exe"
def smi(): return subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
def load(): return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.gr,power.draw,memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
def busy():                                     # somebody else at work? the desktop with a video stays below 45 %
    seen = []
    for _ in range(5): seen.append(int(load().split()[0])); time.sleep(0.4)
    return sorted(seen)[2] >= 50
def ratios(x):                                  # 95th percentile against median of every whole frame
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ("frame_gpu_ms", "whole_with_two_timestamps_only_ms"): yield v["p95"] / v["median"]
            else: yield from ratios(v)
    elif isinstance(x, list):
        for v in x: yield from ratios(v)
S = {}
for q in ("api", "accel", "pipeline", "field", "timing"):
    for size, n in (("S", 3000), ("L", 100000)):
        for t in (1, 8, 16): S[f"{q}_{size}_{t}"] = [q, "--boxes", n, "--time-samples", t]
for size, n in (("S", 3000), ("L", 100000)): S[f"same_{size}"] = ["same", "--boxes", n]
S["gentle_L_100"] = ["gentle", "--boxes", 100000, "--time-samples", 100]
S["gentle_L_100_two"] = ["gentle", "--boxes", 100000, "--time-samples", 100, "--depth", 2]
S["pieces"] = ["pieces"]
for t in (8, 16): S[f"dust_{t}"] = ["dust", "--boxes", 100000, "--time-samples", t, "--out", here / "results"]
S["compile"] = ["compile", "--repeats", 20]
want = sys.argv[1:]                              # names or beginnings of names; series that have a result are skipped
names = [k for k in S if (not want or any(k.startswith(w) for w in want)) and not (out / f"{k}.json").exists()]
if not (out / "nvidia-smi_before.txt").exists(): (out / "nvidia-smi_before.txt").write_text(time.strftime("%F %T\n") + smi())
with open(out / "log.txt", "a", buffering=1) as log:
    for k in names:
        noisy = 0
        while True:
            time.sleep(1.5)                     # leave the desktop a breath between series
            if busy():
                log.write(f"{time.strftime('%T')} the card is busy, waiting: {load()}\n")
                while busy(): time.sleep(10)
            before = load()
            r = subprocess.run([str(exe), *map(str, S[k]), "--json"], capture_output=True, text=True)
            time.sleep(1.5)
            if r.returncode: log.write(f"{k}: exit {r.returncode}\n{r.stderr}\n"); break
            if busy(): log.write(f"{time.strftime('%T')} {k}: somebody else worked on the card, thrown away\n"); continue
            worst = max(ratios(json.loads(r.stdout)), default=1)
            log.write(f"== {time.strftime('%T')} {k}: load before: {before}; worst p95/median {worst:.2f}\n{r.stderr}\n")
            # frames of 2 ms: one turn of the desktop (5 ms) sets their p95, repeating does not help
            if worst >= 1.5 and not k.endswith("_1") and noisy < 2: noisy += 1; log.write("   too noisy, once more\n"); continue
            (out / f"{k}.json").write_text(json.dumps(json.loads(r.stdout), indent=1)); break
time.sleep(3)
(out / "nvidia-smi_after.txt").write_text(time.strftime("%F %T\n") + smi())
