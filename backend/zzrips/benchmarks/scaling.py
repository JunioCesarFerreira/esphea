"""Scaling of zzrips with the population size and the number of objectives.

A synthetic evolutionary process on the DTLZ2 front (the positive orthant of the unit sphere in
M dimensions): every generation N offspring are drawn near random parents and N of the 2N
candidates survive at random. The scale is a multiple of the median nearest-neighbour spacing of
the population. Run inside an environment with zzrips installed:

    python benchmarks/scaling.py --objectives 3 5 8 10 --population 200 1000 --scales 1 1.5 2
"""

import argparse
import time

import numpy as np
from scipy.spatial import cKDTree

import zzrips


def on_front(x: np.ndarray) -> np.ndarray:
    x = np.abs(x)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def evolution(
    rng: np.random.Generator, n: int, m: int, generations: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Points, first and last steps (P_0 -> R_1 <- P_1 -> ...) and the population spacing."""
    population = on_front(rng.normal(size=(n, m)))
    spacing = float(np.median(cKDTree(population).query(population, k=2)[0][:, 1]))
    points = [population]
    first = [np.zeros(n, np.int64)]
    last = [np.zeros(n, np.int64)]
    alive = np.arange(n)
    for t in range(1, generations + 1):
        parents = np.concatenate(points)[rng.choice(alive, n)]
        children = on_front(parents + rng.normal(scale=spacing / 2, size=parents.shape))
        ids = np.arange(sum(len(p) for p in points), sum(len(p) for p in points) + n)
        points.append(children)
        first.append(np.full(n, 2 * t - 1))
        last.append(np.full(n, 2 * t - 1))
        candidates = np.concatenate((alive, ids))
        alive = np.sort(rng.choice(candidates, n, replace=False))
        last_all = np.concatenate(last)
        last_all[candidates] = 2 * t - 1
        last_all[alive] = 2 * t
        last = [last_all]
    return (
        np.concatenate(points),
        np.concatenate(first).astype(np.int32),
        np.concatenate(last).astype(np.int32),
        spacing,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objectives", type=int, nargs="+", default=[3, 5, 8, 10])
    parser.add_argument("--population", type=int, nargs="+", default=[200, 1000])
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--dimension", type=int, default=1)
    parser.add_argument("--max-gib", type=float, default=8.0)
    args = parser.parse_args()
    print("M\tN\tscale\tsimplices\theld\tbars\tseconds\tpeak MiB")
    for m in args.objectives:
        for n in args.population:
            rng = np.random.default_rng(m * 100_000 + n)
            points, first, last, spacing = evolution(rng, n, m, args.generations)
            for scale in args.scales:
                start = time.perf_counter()
                try:
                    barcode = zzrips.rips_zigzag(
                        points,
                        first,
                        last,
                        scale * spacing,
                        args.dimension,
                        max_bytes=int(args.max_gib * (1 << 30)),
                    )
                except zzrips.MemoryBudgetExceededError:
                    print(f"{m}\t{n}\t{scale:g}\tover {args.max_gib:g} GiB", flush=True)
                    continue
                seconds = time.perf_counter() - start
                s = barcode.stats
                total = s["simplices"] + s["certified"] + s["forgotten"]
                print(
                    f"{m}\t{n}\t{scale:g}\t{total:,}\t{s['simplices']:,}\t{len(barcode)}\t"
                    f"{seconds:.2f}\t{s['peak_bytes'] / 2**20:.0f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
