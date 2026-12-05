"""Run one Python-side engine on one zigzag and print one JSON line (seconds, memory, bars).

    python engines.py zzrips <in.zzs> <bars.txt>                  # explicit simplices, same input as all
    python engines.py dionysus <in.zzs> <bars.txt>                # fast_zigzag + homology_persistence
    python engines.py zzrips-rips <seq.npz> <scale> <max-dim> <rips|union> <bars.txt> [noshortcuts]

The input is read and converted to what the engine takes before the clock starts; memory is the
peak resident size during the computation minus the resident size when it starts (the peak is
reset through /proc/self/clear_refs), so the input itself is not counted. ``zzrips-rips`` takes
the points instead of the simplices: it enumerates the Rips complexes itself while streaming.
"""

import gc
import json
import sys
import time

import numpy as np


def status_mib(key: str) -> float:
    for line in open("/proc/self/status"):
        k, v = line.split(":", 1)
        if k == key:
            return int(v.split()[0]) / 1024
    raise KeyError(key)


def start() -> float:
    gc.collect()
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    return status_mib("VmRSS")


def write_bars(path: str, bars: list[tuple[int, int, int]]) -> None:
    with open(path, "w") as f:
        f.writelines(f"{d} {b} {e}\n" for d, b, e in bars)


def main() -> None:
    engine, path = sys.argv[1], sys.argv[2]
    rss0 = status_mib("VmRSS")
    out = {"engine": engine}
    if engine in ("zzrips", "dionysus"):
        from sequences import read_zzs

        z = read_zzs(path)
        bars_path = sys.argv[3]
        n_steps, max_dim = z["n_steps"], z["max_dim"]
        out["simplices"] = len(z["dims"])
    if engine == "zzrips":
        from zzrips import _core

        sizes = (z["dims"] + 1).astype(np.uint8)
        verts, first, last = (np.ascontiguousarray(z[k]) for k in ("verts", "first", "last"))
        base = start()
        t = time.perf_counter()
        r = _core.filtration_zigzag(verts, sizes, first, last, n_steps, max_dim, 1 << 40, [], False, None)
        out["seconds"] = time.perf_counter() - t
        bars = [(int(d), int(b), int(e)) for d, b, e in zip(r["dim"], r["birth"], r["death"]) if b < e]
        out["stats"] = {k: v for k, v in r["stats"].items() if isinstance(v, (int, float))}
    elif engine == "dionysus":
        import dionysus

        offsets = np.concatenate(([0], np.cumsum(z["dims"].astype(np.int64) + 1)))
        verts = z["verts"].tolist()
        simplices = [verts[offsets[i]:offsets[i + 1]] for i in range(len(z["dims"]))]
        times = [[int(a), int(b) + 1] for a, b in zip(z["first"], z["last"])]
        del verts, z
        base = start()
        t = time.perf_counter()
        cone = dionysus.fast_zigzag(simplices, times)
        reduced = dionysus.homology_persistence(cone, method="clearing")
        diagrams = dionysus.init_zigzag_diagrams(reduced, cone)
        out["seconds"] = time.perf_counter() - t
        out["cone_cells"] = len(cone)
        bars = []
        for d in range(min(max_dim + 1, len(diagrams))):
            for diagram in diagrams[d].values():
                for p in diagram:
                    e = n_steps if np.isinf(p.death) else min(int(p.death), n_steps)
                    if int(p.birth) < e:
                        bars.append((d, int(p.birth), e))
    elif engine == "zzrips-rips":
        import zzrips
        from esphea.topology.zigzag import MiddleComplex, discarded_offspring
        from sequences import load

        seq, spacing = load(path)
        scale, max_dim, middle, bars_path = float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
        shortcuts = not (len(sys.argv) > 7 and sys.argv[7] == "noshortcuts")
        out["engine"] = "zzrips-rips" + ("" if shortcuts else "-noshortcuts")
        keep = (np.ones(len(seq.points), bool) if middle == MiddleComplex.RIPS
                else ~discarded_offspring(seq.first, seq.last))
        pts = np.ascontiguousarray(seq.points[keep])
        first, last = seq.first[keep].astype(np.int32), seq.last[keep].astype(np.int32)
        base = start()
        t = time.perf_counter()
        r = zzrips.rips_zigzag(pts, first, last, scale * spacing, max_dim, n_steps=seq.n_steps, shortcuts=shortcuts)
        out["seconds"] = time.perf_counter() - t
        bars = [(int(d), int(b), int(e)) for d, b, e in zip(r.dimension, r.birth, r.death) if b < e]
        out["stats"] = {k: v for k, v in r.stats.items() if isinstance(v, (int, float))}
    else:
        sys.exit(__doc__)
    peak = status_mib("VmHWM")
    out.update(peak_mib=peak, net_mib=peak - base, input_mib=base - rss0, bars=len(bars))
    write_bars(bars_path, sorted(bars))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
