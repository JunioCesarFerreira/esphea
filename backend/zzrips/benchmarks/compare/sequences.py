"""Zigzag inputs of the comparison: point sequences with lifespans, and their explicit simplices.

    python sequences.py export <snapshot-dir> <out.npz>          # a stored run (DTLZ2: no scaling)
    python sequences.py generate <nsga2|nsga3> <M> <N> <gens> <out.npz>   # a fresh DTLZ2 run
    python sequences.py simplices <seq.npz> <scale> <max-dim> <rips|union> <out.zzs>

A sequence holds the objective vectors of every individual, the first and last zigzag step it is
present on (P_0 -> R_1 <- P_1 -> ...) and the spacing: the median nearest-neighbour distance in
the final population. The scale of a zigzag is a multiple of that spacing.

``simplices`` writes the whole zigzag explicitly (every simplex with its first and last step) with
the platform's reference enumeration, so that every engine computes the same zigzag. Format ZZS1
(little endian): magic, uint32 n_steps, uint32 max_dim, uint64 n_simplices, uint64 n_vertices,
uint8 dim[n], int32 first[n], int32 last[n], uint32 vertices[n_vertices].
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from esphea.experiments.storage import SnapshotReader
from esphea.topology.clouds import Identity
from esphea.topology.zigzag import MiddleComplex, ZigzagSequence, zigzag_complex


def save(seq: ZigzagSequence, out: str) -> None:
    pop = seq.points[seq.vertices(seq.n_steps - 1, MiddleComplex.RIPS)]
    spacing = float(np.median(cKDTree(pop).query(pop, k=2)[0][:, 1]))
    np.savez(out, points=seq.points, first=seq.first, last=seq.last,
             n_generations=seq.n_generations, spacing=spacing)
    print(json.dumps({"out": out, "individuals": len(seq.points), "generations": seq.n_generations,
                      "objectives": seq.points.shape[1], "spacing": spacing}))


def load(path: str) -> tuple[ZigzagSequence, float]:
    d = np.load(path)
    return ZigzagSequence(d["points"], d["first"], d["last"], int(d["n_generations"])), float(d["spacing"])


def export(snapshots: str, out: str) -> None:
    save(ZigzagSequence.from_snapshots(SnapshotReader(Path(snapshots)), Identity()), out)


def generate(algorithm: str, m: int, n: int, generations: int, out: str) -> None:
    from esphea.algorithms import NSGA2, NSGA3
    from esphea.core import MaxGenerations
    from esphea.experiments.observers import SnapshotObserver
    from esphea.experiments.storage import SnapshotWriter
    from esphea.problems import DTLZ2
    from esphea.reference_directions import das_dennis, das_dennis_partitions_for

    problem = DTLZ2(n_obj=m)
    with tempfile.TemporaryDirectory() as tmp:
        writer = SnapshotWriter(Path(tmp), n_var=problem.n_var, n_obj=m, decision_variables=False)
        if algorithm == "nsga3":
            alg = NSGA3(problem, ref_dirs=das_dennis(m, das_dennis_partitions_for(m, n)))
        else:
            alg = NSGA2(problem, pop_size=n)
        alg.run(MaxGenerations(generations), np.random.default_rng(1), [SnapshotObserver(writer, every=1)])
        save(ZigzagSequence.from_snapshots(SnapshotReader(Path(tmp)), Identity()), out)


def simplices(seq_path: str, scale: float, max_dim: int, middle: str, out: str) -> None:
    seq, spacing = load(seq_path)
    s, times = zigzag_complex(seq, scale * spacing, max_dim, max_simplices=10**10, middle=MiddleComplex(middle))
    n = len(s)
    dims = np.fromiter((len(x) - 1 for x in s), np.uint8, n)
    verts = np.fromiter((v for x in s for v in x), np.uint32, int(dims.sum(dtype=np.int64)) + n)
    t = np.asarray(times, np.int32)
    del s, times
    with open(out, "wb") as f:
        f.write(b"ZZS1")
        f.write(np.array([seq.n_steps, max_dim], np.uint32).tobytes())
        f.write(np.array([n, len(verts)], np.uint64).tobytes())
        f.write(dims.tobytes())
        f.write(np.ascontiguousarray(t[:, 0]).tobytes())
        f.write(np.ascontiguousarray(t[:, 1] - 1).tobytes())  # [insert, remove) -> last step
        f.write(verts.tobytes())
    print(json.dumps({"out": out, "simplices": n, "epsilon": scale * spacing, "n_steps": seq.n_steps,
                      "by_dimension": np.bincount(dims).tolist()}))


def read_zzs(path: str) -> dict:
    with open(path, "rb") as f:
        assert f.read(4) == b"ZZS1"
        n_steps, max_dim = np.frombuffer(f.read(8), np.uint32)
        n, nv = np.frombuffer(f.read(16), np.uint64)
        n, nv = int(n), int(nv)
        dims = np.frombuffer(f.read(n), np.uint8)
        first = np.frombuffer(f.read(4 * n), np.int32)
        last = np.frombuffer(f.read(4 * n), np.int32)
        verts = np.frombuffer(f.read(4 * nv), np.uint32)
    return dict(n_steps=int(n_steps), max_dim=int(max_dim), dims=dims, first=first, last=last, verts=verts)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "export":
        export(a[0], a[1])
    elif cmd == "generate":
        generate(a[0], int(a[1]), int(a[2]), int(a[3]), a[4])
    elif cmd == "simplices":
        simplices(a[0], float(a[1]), int(a[2]), a[3], a[4])
    else:
        sys.exit(__doc__)
