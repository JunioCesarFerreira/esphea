# zzrips

Streaming zigzag persistent homology over Z/2, built for Vietoris–Rips complexes of large point
clouds whose points have lifespans, such as the populations of an evolutionary algorithm.

A zigzag is a sequence of simplicial complexes `K_0, K_1, ..., K_{n-1}` where each complex contains
the next one or is contained in it. zzrips returns its barcode: every bar is a homology class alive
on the steps `birth .. death - 1` (`death == n_steps` when the class is alive at the end). On request
it also returns zigzag representatives: one cycle per step, with consecutive cycles homologous in
the larger of the two complexes.

```python
import numpy as np
import zzrips

rng = np.random.default_rng(0)
points = rng.random((1000, 5))
first = rng.integers(0, 10, 1000)  # point i is present on the steps first[i] .. last[i]
last = first + rng.integers(0, 4, 1000)
barcode = zzrips.rips_zigzag(
    points, first, last, epsilon=0.3, max_dimension=1, representatives=5
)  # representatives of the 5 longest bars of each dimension
barcode.dimension, barcode.birth, barcode.death  # one entry per bar
for bar, cycles in barcode.representatives.items():
    for piece in cycles:  # Representative(start, end, simplices)
        print(bar, piece.start, piece.end, len(piece.simplices))
```

`zzrips.zigzag(simplices, first, last, max_dimension)` takes explicit simplices with lifespans
instead; a simplex may come back after it left. In both cases the simplices that leave between two
steps are removed before the ones that arrive are inserted, so the zigzag passes through the
intersection of the two complexes.

Other options: `max_bytes` (memory budget, `MemoryBudgetExceededError` beyond it),
`callback(step, n_steps)` (progress; return `True` to stop with `InterruptedError`). The GIL is
released during the computation, so several zigzags can run in threads.

## How it works

**Streaming.** The zigzag is processed transition by transition: only the simplices of the current
complex are held, so memory follows the largest complex of a step instead of the whole sequence
(what a batch algorithm such as FastZigzag has to hold, twice). For a Rips zigzag the stream keeps
the epsilon-graph of the live points; the points that arrive are joined to it with a kd-tree, and
the new simplices are the cliques that contain an arriving point.

**Engine.** For every dimension the engine keeps a basis of the chain group of the current complex:
cycles of the live bars, boundaries, and the chains they bound. The bar cycles form a basis of
homology compatible with the right filtration of Carlsson, de Silva and Morozov (2009): a bar born
by an insertion takes the top order, one born by a removal the bottom order, and the basis only
changes by adding a column to one of higher order. An insertion that kills a class kills the bar
of highest order among those that sum to the class of its boundary; a removal that kills a class
kills the one of lowest order among the cycles that contain the simplex.

Removals are known in advance (they are the ends of the lifespans), and that is what makes them
cheap: simplices are ordered by a key that grows with how soon they leave, and the cycles and
boundaries are kept in echelon form for that order. The simplex that leaves next has the largest
key of its dimension, so it is the lowest entry of at most one of them, and of exactly the chains
that contain it, which are filed by lowest entry: no search is needed, and the chains need no
echelon form. Among simplices that leave together, the one inserted later has the larger key, so
the pivots follow the insertion order as in ordinary persistence and the reductions stay local
(this choice alone is worth an order of magnitude with many objectives). When an insertion kills a
class, its boundary replaces the dying cycle in the basis (it has coefficient one in the
expansion), which keeps the boundaries as short as the boundaries of single simplices.

**Rebuilds.** Over a long zigzag the chains accumulate the cycles they receive when classes die
by removals, and the reductions slow down (by an order of magnitude after a few dozen generations
of a dense many-objective run). The boundaries and their chains carry no bar, so any basis of them
will do: when the work of the reductions since the last rebuild reaches four times the estimated
cost of a rebuild, they are computed afresh for the current complex, and the bar cycles are settled
among them (receiving boundaries does not change their classes). Rebuilds take a bounded share of
the time, and the rule only depends on the operations, so the two passes of the representatives
agree. Bars born and killed within one transition (alive on no step) are never stored: in dense
Rips zigzags they outnumber the bars by two orders of magnitude.

**Exact shortcuts.** In a Rips complex at a large scale most top-dimensional simplices (triangles,
for `max_dimension = 1`) do not change any reported homology. Three rules avoid most of the work,
and none changes the barcode (the tests check it against the plain algorithm and Dionysus):

* *cone certificate*: a top simplex `t` is left out when a live point `x`, adjacent to all of `t`
  and staying at least as long, cones its boundary off with simplices `x + f` (`f` a facet of `t`)
  that were processed before `t`. Then `d(t)` bounds in the kept simplices during the whole life
  of `t`, so leaving `t` out changes no homology below the top dimension, naturally in the
  inclusions;
* *forgetting*: a top simplex whose boundary already bounds, and that leaves before every simplex
  of the chain it bounds with, is never needed; it is dropped after the reduction;
* *elementary expansions*: a simplex `s` inserted together with a coface `s + x` whose other facets
  are present is a free face; the pair is inserted at once, without creating the cycle that the
  coface would kill straight away.

**Representatives.** A change of basis may add the cycle of a lower bar to the cycle of a higher
one, which changes its class. To return zigzag representatives, a first pass records these
changes; a second pass records the cycles of the requested bars and of the bars they depend on, and
the history of each receiver is rewritten with the history of the giver. The tests check every
representative by linear algebra: cycles, not boundaries, homologous in the larger complex from
step to step, and with the right conditions at birth and death.

## Performance

[`benchmarks/compare`](benchmarks/compare/README.md) compares zzrips with Dionysus, FastZigzag
and GUDHI on zigzags of real DTLZ2 runs: the same simplices and order of operations for every
engine, one core, and the barcodes checked to be identical. The runs are NSGA-II with 5
objectives (42 612 individuals over 200 generations) and NSGA-III with 10 objectives (108 116
individuals over 150 generations). Scales are multiples of the median nearest-neighbour distance
in the final population. The table gives median time and peak memory above the start of the
computation:

| zigzag | simplices | zzrips | Dionysus | FastZigzag | GUDHI | zzrips from the points |
| --- | --- | --- | --- | --- | --- | --- |
| 5 objectives; H1, all candidates, 3 × spacing | 4.8 M | 3.7 s, 144 MiB | 17.9 s, 1 994 MiB | 147 s, 1 097 MiB | 281 s, 192 MiB | 2.3 s, 4.6 MiB |
| 5 objectives; H2, union, 2 × spacing | 0.85 M | 1.0 s, 27 MiB | 3.0 s, 350 MiB | 3.0 s, 209 MiB | 13.5 s, 24 MiB | 0.46 s, 2.5 MiB |
| 10 objectives; H1, all candidates, 1 × spacing | 3.9 M | 2.8 s, 127 MiB | 23.3 s, 1 663 MiB | > 30 min | > 30 min | 6.1 s, 47 MiB |
| 10 objectives; H2, union, 1 × spacing | 8.0 M | 11.5 s, 528 MiB | 36.4 s, 3 768 MiB | > 30 min | > 30 min | 4.3 s, 235 MiB |
| 10 objectives; H1, all candidates, 1.5 × spacing | 43.7 M | 115 s, 1 322 MiB | > 24 GB | > 30 min | > 30 min | 61 s, 216 MiB |

**Same simplices:**

* **Dionysus:** zzrips is 3 to 8 times faster than Dionysus' fast zigzag and uses 7 to 18 times
  less memory.
* **GUDHI** (Maria and Oudot's streaming algorithm) needs memory of the same order as zzrips. Its
  removals move each cell to the end of the filtration by transpositions, so it falls behind as
  the complexes grow: up to 76 times slower with 5 objectives.
* **FastZigzag** wins only on the smallest zigzags.

**From the points:** the Rips stream needs no simplex list. Enumerating that list beforehand
takes more than 24 GB at the larger scales with 10 objectives. The exact shortcuts usually make
the Rips stream faster still.

Dense scales with H2 are the hardest case: on an NSGA-III run with five objectives (population
1 820, 220 220 individuals over 120 generations, every candidate in the middle complexes, up to 2.8 M
live simplices), the barcode of H0–H2 at a scale where a point has 56 neighbours on average takes
about 30 minutes and 1 GB, and the representatives as much again. Without the rebuilds the same
zigzag slowed down to 100 s per step; without dropping the bars alive on no step (100 M of them) it
did not fit in 2 GiB.

Memory follows the largest complex of a step. Time follows the work of the reductions, which is
small away from the scale where the complexes start to percolate and grows steeply around it,
more so with many objectives (distances concentrate, so the complexes change quickly with the
scale). `benchmarks/scaling.py` measures a synthetic process for any number of objectives and
population size.

## Building and testing

The package builds with scikit-build-core and nanobind (C++20; libstdc++ is linked statically):

```sh
pip install ./zzrips          # or: uv pip install ./zzrips
pytest zzrips/tests           # needs dionysus for the comparisons with Dionysus
```

## Limits

* homology up to dimension 3 (simplices up to dimension 4), up to 2^20 steps and 2^32 live
  simplices;
* coefficients in Z/2 only;
* the number of simplices of a step still grows quickly with the scale and the dimension of the
  points; the budget stops a computation that would not fit.

## License

MIT.
