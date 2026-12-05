"""Run the comparison: every engine on every case, in fresh containers, and check the barcodes.

    python bench.py --work DIR [--cases m5-x2-rips-h1 ...] [--repeats 3] [--cpu 2] [--memory 24g]

Runs on the host (Docker). The sequences (DIR/<name>.npz) must exist; see sequences.py. For each
case the explicit zigzag (DIR/<case>.zzs) is written once, then each engine runs ``repeats`` times
(once when a run takes more than ``--long`` seconds), each run in a new container pinned to one
CPU, with a memory limit and a time limit. Results are appended to DIR/results.jsonl; every
barcode is compared with the one of zzrips on the same simplices.

The run resumes: an engine that already has a row for a case is not run again. An engine that ran
out of time on a sequence, dimension and middle complex is not run at the larger scales of the same
sequence, dimension and middle complex (their complexes contain the smaller one at every step); a
``timeout`` row with ``"skipped": true`` is written instead.
"""

import argparse
import itertools
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE = "zzrips-compare"
ENGINES = ["zzrips", "zzrips-rips", "zzrips-rips-noshortcuts", "gudhi", "fzz", "dionysus"]
SEQUENCES = {"m3": "M = 3, NSGA-II", "m5": "M = 5, NSGA-II", "m10": "M = 10, NSGA-III"}


def cases() -> dict[str, tuple[str, float, int, str]]:
    out = {}
    for seq, scale, middle in itertools.product(SEQUENCES, (1.0, 1.5, 2.0, 3.0), ("rips", "union")):
        out[f"{seq}-x{scale:g}-{middle}-h1"] = (seq, scale, 1, middle)
    for seq, scale in itertools.product(SEQUENCES, (1.0, 1.5, 2.0)):
        out[f"{seq}-x{scale:g}-union-h2"] = (seq, scale, 2, "union")
    return out


def docker(work: Path, args: list[str], cpu: str, memory: str, timeout: float) -> tuple[str, str]:
    name = f"zzrips-compare-{os.getpid()}-{time.monotonic_ns()}"
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "--cpuset-cpus", cpu, "--memory", memory,
           "--memory-swap", memory, "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp",
           "-e", "PYTHONPATH=/code", "-e", "OMP_NUM_THREADS=1", "-e", "OPENBLAS_NUM_THREADS=1",
           "-v", f"{HERE}:/code:ro", "-v", f"{work}:/work", "-w", "/work", "--entrypoint", args[0], IMAGE, *args[1:]]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return "", "timeout"
    lines = [line for line in p.stdout.splitlines() if line.startswith("{")]
    if p.returncode == 137:
        return "", "out of memory"
    if p.returncode or not lines:
        return "", (p.stderr.strip().splitlines() or ["failed"])[-1][:300]
    return lines[-1], ""


def engine_args(engine: str, case: str, spec: tuple, bars: str) -> list[str]:
    seq, scale, dim, middle = spec
    if engine == "gudhi":
        return ["gudhi_zz", f"{case}.zzs", bars]
    if engine == "fzz":
        return ["fzz_zz", f"{case}.zzs", bars]
    if engine in ("zzrips", "dionysus"):
        return ["python", "/code/engines.py", engine, f"{case}.zzs", bars]
    extra = ["noshortcuts"] if engine.endswith("noshortcuts") else []
    return ["python", "/code/engines.py", "zzrips-rips", f"{seq}.npz", str(scale), str(dim), middle, bars, *extra]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--cases", nargs="*")
    p.add_argument("--engines", nargs="*", default=ENGINES)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--long", type=float, default=60.0, help="seconds above which a run is not repeated")
    p.add_argument("--cpu", default="2", help="CPU the containers are pinned to (a performance core)")
    p.add_argument("--memory", default="24g")
    p.add_argument("--timeout", type=float, default=1800.0)
    a = p.parse_args()
    work = a.work.resolve()
    results = work / "results.jsonl"
    all_cases = cases()
    done, timed_out = set(), {}
    if results.exists():
        for r in map(json.loads, filter(str.strip, results.open())):
            if r.get("engine") == "simplices":
                continue
            done.add((r["case"], r["engine"]))
            if r.get("error") == "timeout":
                key = (r["sequence"], r["dimension"], r["middle"], r["engine"])
                timed_out[key] = min(timed_out.get(key, r["scale"]), r["scale"])
    for case in a.cases or all_cases:
        spec = all_cases[case]
        seq, scale, dim, middle = spec
        zzs = work / f"{case}.zzs"
        if not zzs.exists():
            line, err = docker(work, ["python", "/code/sequences.py", "simplices", f"{seq}.npz", str(scale),
                                      str(dim), middle, f"{case}.zzs"], a.cpu, a.memory, a.timeout)
            if err:
                print(json.dumps({"case": case, "stage": "simplices", "error": err}), flush=True)
                with results.open("a") as f:
                    f.write(json.dumps({"case": case, "engine": "simplices", "error": err}) + "\n")
                continue
            (work / f"{case}.json").write_text(line + "\n")
        info = json.loads((work / f"{case}.json").read_text())
        reference = None
        if (case, "zzrips") in done and (work / f"bars-{case}-zzrips.txt").exists():
            reference = sorted((work / f"bars-{case}-zzrips.txt").read_text().splitlines())
        for engine in a.engines:
            if (case, engine) in done:
                continue
            key = (seq, dim, middle, engine)
            if key in timed_out and timed_out[key] < scale:
                row = {"case": case, "sequence": seq, "scale": scale, "dimension": dim, "middle": middle,
                       "simplices": info["simplices"], "engine": engine, "repeat": 0, "error": "timeout",
                       "skipped": True, "timed_out_at": timed_out[key]}
                with results.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps({k: row[k] for k in ("case", "engine", "error", "skipped")}), flush=True)
                continue
            for rep in range(a.repeats):
                bars = f"bars-{case}-{engine}.txt"
                started = time.time()
                line, err = docker(work, engine_args(engine, case, spec, bars), a.cpu, a.memory, a.timeout)
                row = {"case": case, "sequence": seq, "scale": scale, "dimension": dim, "middle": middle,
                       "simplices": info["simplices"], "engine": engine, "repeat": rep,
                       "wall": round(time.time() - started, 1),
                       "load": float(open("/proc/loadavg").read().split()[0])}
                if err:
                    row["error"] = err
                else:
                    row.update({k: v for k, v in json.loads(line).items() if k not in ("engine", "simplices")})
                    got = sorted((work / bars).read_text().splitlines())
                    if engine == "zzrips":
                        reference = got
                    row["identical"] = None if reference is None else got == reference
                with results.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(json.dumps({k: row.get(k) for k in ("case", "engine", "repeat", "seconds", "net_mib",
                                                          "bars", "identical", "error")}), flush=True)
                if err == "timeout":
                    timed_out[key] = min(timed_out.get(key, scale), scale)
                if err or row.get("seconds", 0) > a.long:
                    break


if __name__ == "__main__":
    main()
