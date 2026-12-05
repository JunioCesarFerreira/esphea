# zzrips against other zigzag persistence engines

A comparison of zzrips with the zigzag engines a reader would choose instead, on the same zigzags,
with identical barcodes checked in every run.

| Engine | Algorithm | Memory model |
|---|---|---|
| `zzrips` | streaming, removals ordered by their known time (this library), explicit simplices | current complex |
| `zzrips-rips` | the same engine fed by its own streaming Rips enumeration, with the exact shortcuts (cone certificates, forgotten top simplices, elementary collapses) | current complex |
| `zzrips-rips-noshortcuts` | as above, shortcuts off | current complex |
| `gudhi` | GUDHI 3.13 `Zigzag_persistence`, Maria and Oudot's streaming algorithm | current complex |
| `fzz` | FastZigzag (Dey and Hou, ESA 2022), reference implementation with PHAT | whole zigzag (twice) |
| `dionysus` | Dionysus 2 `fast_zigzag` + `homology_persistence` (FastZigzag reduction) | whole zigzag (twice) |

## Protocol

- **Same input.** Every zigzag is enumerated once (`sequences.py simplices`, the platform's
  reference enumeration) into a `.zzs` file: every simplex with its first and last step. `zzrips`,
  `gudhi`, `fzz` and `dionysus` read that file; the operations are fed in the same order
  (entering a step, removals from the highest dimension down, then insertions from the lowest up).
  `zzrips-rips` takes the points and enumerates the complexes itself: it measures the full
  pipeline that no other engine offers, and is reported separately.
- **What is timed.** Only the computation: reading the input, converting it to what the engine
  takes, ordering the operations and finding the faces of each simplex (GUDHI) happen before
  the clock starts.
- **Memory.** Peak resident memory during the computation minus the resident memory when it
  starts (`/proc/self/status`, peak reset through `/proc/self/clear_refs`), measured the same way
  in every engine; the input held by the driver is not counted.
- **Machine.** One run per fresh container (`--network none`), pinned to one performance core
  (`--cpuset-cpus`), single-threaded, memory limit 24 GB, time limit 30 min. Repeated three times
  (once when a run exceeds 60 s); medians reported. An engine that runs out of time is not run at
  the larger scales of the same sequence, dimension and middle complex (recorded as out of time).
- **Correctness.** Every barcode (bars alive on at least one step, in step coordinates) is
  compared with the one of `zzrips` on the same simplices.
- **Builds.** The C++ engines are built from pinned upstream commits with the flags zzrips is
  built with (`-O3 -DNDEBUG`, no `-march`); see the `Dockerfile` and `versions.json` in the image.
  FastZigzag may not be redistributed and is only fetched while building the image.

## Workloads

Real evolutionary runs on DTLZ2, as point sequences with lifespans (`P_0 -> R_1 <- P_1 -> ...`):

| Sequence | Run | Individuals | Generations |
|---|---|---|---|
| `m3` | NSGA-II, M = 3, N = 100 (campaign 4, `dev-dtlz2-nsga2/0`) | 40,000 | 399 |
| `m5` | NSGA-II, M = 5, N = 212 (study `dtlz2m5-nsga2`, run 0) | 42,612 | 200 |
| `m10` | NSGA-III, M = 10, 715 reference directions, N = 716 (`sequences.py generate`, seed 1) | 108,116 | 150 |

Scales are multiples (1, 1.5, 2, 3) of the spacing, the median nearest-neighbour distance in the
final population; H1 with the `rips` (all candidates) and `union` middle complexes, H2 with `union`
(scales 1, 1.5, 2).

## Running

```sh
# from backend/zzrips, after `make` has built the esphea-backend-dev image
docker build -t zzrips-compare -f benchmarks/compare/Dockerfile benchmarks/compare
W=/path/to/work
# the sequences, in the image (export needs the run's snapshot directory mounted)
python sequences.py export <campaign-4>/dev-dtlz2-nsga2/0 $W/m3.npz
python sequences.py export <runs>/<m5-run-id>/attempt-1 $W/m5.npz
python sequences.py generate nsga3 10 500 150 $W/m10.npz   # 500 asks for 715 directions
python3 benchmarks/compare/bench.py --work $W --cpu 10     # on the host; appends to $W/results.jsonl
python3 benchmarks/compare/report.py $W/results.jsonl
```

`bench.py` resumes: an engine with a row for a case is not run again. An engine that runs out of
time is not run at the larger scales of the same sequence, dimension and middle complex.

## Results (2026-12-02)

Intel i7-13620H, one performance core, GCC 14. Medians of time and of memory (peak above the start
of the computation). The 28 cases whose simplices could be enumerated gave identical barcodes
in every engine that finished; the remaining five (`m10`: H1 with `rips` at 2 and 3 times the
spacing, with `union` at 3 times, and H2 at 1.5 and 2 times) did not fit the enumeration in 24 GB.

| Case | Simplices | zzrips | Dionysus | FastZigzag | GUDHI | zzrips-rips |
|---|---|---|---|---|---|---|
| `m5-x3-rips-h1` | 4.8 M | 3.7 s, 144 MiB | 17.9 s, 1,994 MiB | 147 s, 1,097 MiB | 281 s, 192 MiB | 2.3 s, 4.6 MiB |
| `m5-x3-union-h1` | 0.97 M | 1.0 s, 29 MiB | 3.4 s, 407 MiB | 13.0 s, 212 MiB | 15.8 s, 30 MiB | 0.53 s, 1.6 MiB |
| `m5-x2-union-h2` | 0.85 M | 1.0 s, 27 MiB | 3.0 s, 350 MiB | 3.0 s, 209 MiB | 13.5 s, 24 MiB | 0.46 s, 2.5 MiB |
| `m10-x1-rips-h1` | 3.9 M | 2.8 s, 127 MiB | 23.3 s, 1,663 MiB | > 30 min | > 30 min | 6.1 s, 47 MiB |
| `m10-x1-union-h2` | 8.0 M | 11.5 s, 528 MiB | 36.4 s, 3,768 MiB | > 30 min | > 30 min | 4.3 s, 235 MiB |
| `m10-x1.5-rips-h1` | 43.7 M | 115 s, 1,322 MiB | > 24 GB | > 30 min | > 30 min | 61 s, 216 MiB |
| `m10-x2-union-h1` | 39.2 M | 1,089 s, 1,523 MiB | not run | not run | not run | 127 s, 116 MiB |

* **Dionysus** (25 cases): zzrips is 2.8 to 8.2 times faster and uses 7 to 18 times less memory.
* **GUDHI** uses memory of the same order as zzrips (except `m10-x1-union-h1`: 449 MiB against
  31 MiB), but is 1.4 times slower on the smallest zigzags, up to 76 times with M = 5 and about
  2,200 times on `m10-x1-union-h1` (1,016 s against 0.46 s).
* **FastZigzag** is the fastest on the smallest zigzags (below 0.1 s) and between Dionysus and
  GUDHI on the larger ones.
* **zzrips-rips** needs no simplex list. Its shortcuts make it up to 8.6 times faster than zzrips
  on the explicit simplices (`m10-x2-union-h1`), but on `m10-x1-rips-h1` they cost more than they
  save (6.1 s, against 3.9 s without them).

**Driver check.** The slow engines were checked for driver effects:

* **GUDHI.** It spends 81–95 % of its time in removals. This is inherent to Maria and Oudot's
  algorithm, where a removed cell is moved to the end of the filtration by transpositions.
* **GUDHI column types.** The other column types of the persistence matrix change its time by
  at most 35 %. `INTRUSIVE_LIST` is the best of them, 9 % faster on `m5-x2-rips-h1`, and the
  default is kept.
* **FastZigzag.** It spends 97–99 % of its time in PHAT's twist reduction.
* **PHAT variants.** The dualized reduction halves the time but takes 7–58 times more memory, and
  is still slower than Dionysus. Chunk reduction and the `vector_vector` representation are
  slower. The authors' configuration is kept.

The raw results (`results.jsonl`) and the `.zzs` files (up to 0.9 GB each) are not in the
repository.
