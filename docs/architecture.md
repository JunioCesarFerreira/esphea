# Architecture

This document describes the implemented platform, its execution and storage contracts, and how
to extend it. For installation and the research motivation, see the [main README](../README.md).

- [Overview](#overview)
- [Backend layers](#backend-layers)
- [Execution, progress and cancellation](#execution-progress-and-cancellation)
- [Recovery of lost workers](#recovery-of-lost-workers)
- [Persistent-homology analyses](#persistent-homology-analyses)
- [Frontend](#frontend)
- [Extending](#extending)
- [Supply-chain policy](#supply-chain-policy)

## Overview

The [Compose configuration](../docker-compose.yml) runs a static frontend, an HTTP API and a
shared pool of RQ workers. PostgreSQL owns durable job state; Redis carries queue entries,
live events and cancellation flags. Snapshots and analysis results live on the shared data mount.

```mermaid
flowchart LR
    Browser["Browser<br/>React + TypeScript"]
    Frontend["frontend<br/>nginx"]
    API["api<br/>FastAPI"]
    Redis[("redis<br/>RQ queue, pub/sub, cancellation")]
    Worker["worker × N<br/>Runs and offline analyses"]
    Watchdog["watchdog<br/>Job recovery"]
    Migrate["migrate<br/>Alembic, one-shot"]
    DB[("postgres<br/>Configurations, job state, metrics")]
    Data[("./data/runs<br/>Parquet and metadata")]

    Browser <-->|"HTTP / WebSocket"| Frontend
    Frontend <-->|"/api proxy"| API
    API <-->|"Queue, workers, cancellation, run events"| Redis
    Redis -->|"RQ jobs"| Worker
    Worker -->|"Run events"| Redis
    API <-->|"Read and write"| DB
    Worker -->|"Metrics, status, heartbeats"| DB
    Worker <-->|"Read snapshots, write results"| Data
    API -->|"Read snapshots and results"| Data
    Watchdog <-->|"Leases and retries"| DB
    Watchdog -->|"Re-enqueue missing jobs, report sweeps"| Redis
    Watchdog -->|"Discard stale attempt files"| Data
    Migrate -->|"Schema migrations"| DB
```

| Service    | Responsibility                                                                                       |
| ---------- | ---------------------------------------------------------------------------------------------------- |
| `frontend` | Static React build served by nginx, which also proxies `/api` to the API.                            |
| `api`      | Validates configurations, manages experiments, serves results and live events.                       |
| `worker`   | Executes one RQ job per run or analysis attempt; scale with `docker compose up -d --scale worker=N`. |
| `watchdog` | Recovers runs and analyses with expired leases or missing queue entries.                             |
| `migrate`  | One-shot Alembic migration before the API and workers start.                                         |
| `postgres` | Experiment and analysis configurations, job state, batches and per-generation run metrics.           |
| `redis`    | Job queue and worker registry (RQ), run events (pub/sub), cancellation flags, watchdog reports.      |

Backend containers start as root only long enough to adopt the owner of the mounted `./data`
directory, then drop privileges to that user (`backend/docker-entrypoint.sh`). Files written by
the workers therefore belong to the host user with no configuration.

`migrate` must finish successfully before `api`, `worker` and `watchdog` start. PostgreSQL data
is stored in the `pgdata` volume. Redis persistence is disabled in Compose, so the watchdog
reconstructs missing queue entries from PostgreSQL after a Redis restart. Live pub/sub events
are transient; durable state and results are read through the API.

## Backend layers

The backend lives in [`backend/src/esphea/`](../backend/src/esphea/). The numerical domain has
no HTTP, database or queue dependencies. Services coordinate execution and storage; delivery
modules wire them to infrastructure. Arrows below show the main dependency directions, grouping
related packages rather than listing every import.

```mermaid
flowchart TB
    Delivery["api / worker<br/>HTTP and RQ entry points"] --> Services["services<br/>Use cases, leases, supervision"]
    Delivery --> Adapters["persistence / messaging<br/>Repositories, ports, adapters"]
    Services --> Adapters
    Services --> Experiments["experiments<br/>Configuration, registries, observers, snapshots"]
    Services --> Topology["topology<br/>Offline analysis runners"]
    Adapters --> Experiments
    Topology --> Experiments
    Topology --> Core["core<br/>Problem, Population, strategies, loop"]
    Experiments --> Algorithms["algorithms<br/>Strategy compositions"]
    Experiments --> Components["problems / operators / metrics"]
    Algorithms --> Components
    Components --> Core
    Algorithms --> Core
```

| Package         | Responsibility                                                                                     |
| --------------- | -------------------------------------------------------------------------------------------------- |
| `core`          | Problem and population contracts, operator interfaces, records, termination and generational loop. |
| `problems`      | DTLZ, ZDT and IMOP benchmarks, and TOPO fronts of prescribed topology (see below).                 |
| `operators`     | Sampling, mating selection, SBX, polynomial mutation and survival strategies.                      |
| `algorithms`    | NSGA-II, NSGA-III and generational SMS-EMOA assembled from strategies.                             |
| `metrics`       | Quality indicators and classical diversity metrics.                                                |
| `experiments`   | Validated configurations, registries, observers, snapshot storage and run executor.                |
| `topology`      | Point clouds, persistence, diagram distances, zigzag, niche trackers and result storage.           |
| `persistence`   | SQLAlchemy models and repositories.                                                                |
| `messaging`     | Protocols for jobs, events and cancellation, plus Redis/RQ adapters.                               |
| `services`      | Experiment and analysis use cases, result queries, leases, recovery and process supervision.       |
| `api`, `worker` | HTTP/WebSocket endpoints, dependency wiring, RQ tasks and watchdog entry point.                    |

### Benchmark problems

Every problem knows its front (`KnownParetoFront`): a sample of it for IGD, IGD+, GD and the
reference of the hypervolume, and its ideal and nadir points for normalisation. The tests check
each front's topology with the persistence of an alpha complex on a dense sample
(`tests/problems/homology.py`).

| Problem      | M     | Front                                          | Betti numbers  |
| ------------ | ----- | ---------------------------------------------- | -------------- |
| DTLZ1        | 2–15  | Simplex Σf = 0.5, behind 11^k − 1 local fronts | β₀ = 1         |
| DTLZ2        | 2–15  | Octant of the unit sphere                      | β₀ = 1         |
| DTLZ2-H      | 3     | The octant without a cap                       | β₀ = 1, β₁ = 1 |
| DTLZ5        | 3     | An arc of the sphere (degenerate)              | β₀ = 1         |
| DTLZ7        | 2–15  | 2^(M−1) pieces                                 | β₀ = 2^(M−1)   |
| ZDT1, 2, 4   | 2     | Convex (ZDT1, ZDT4) or concave (ZDT2) arc      | β₀ = 1         |
| ZDT3         | 2     | Five arcs                                      | β₀ = 5         |
| ZDT6         | 2     | Concave arc, biased density                    | β₀ = 1         |
| IMOP4        | 3     | A wavy curve (degenerate)                      | β₀ = 1         |
| IMOP5        | 3     | Eight discs on a plane                         | β₀ = 8         |
| IMOP6        | 3     | A grid of strips on a plane                    | β₀ = 1, β₁ = 9 |
| IMOP7        | 3     | Three bands of the sphere meeting at a point   | β₀ = 1         |
| IMOP8        | 3     | A 10 × 10 array of patches                     | β₀ = 100       |
| TOPO (shape) | 3 / 4 | The shape                                      | The shape's    |

DTLZ5 is restricted to three objectives: with more, its front is no longer a curve (Ishibuchi,
Masuda and Nojima, 2016). The IMOP problems follow Tian, Cheng, Zhang, Li and Jin (IEEE CIM, 2019) and the authors' PlatEMO implementation; their position variables pass through
`mean(x)^0.05` and `mean(x)^10`, which crowd uniform samples in a corner of the front.

**TOPO** (`problems/topo.py`) is a construction of this platform for fronts of prescribed
topology. The points of the hyperplane Σf = M/2 are mutually non-dominated, so any closed shape
S drawn on it can be a front. With positions y on the hyperplane (orthonormal basis B), distance
variables z and the Euclidean distance d(y, S),

    f = c + B y + (g(z) + d(y, S)) 1,    g(z) = Σ (z_j − 0.5)².

Points with y in S and g > 0 are dominated by the same y with g = 0. Now take a point with y
outside S, and let s be its nearest point of S. Then f(y) − f(s) = B(y − s) + (g + d) 1. The
first term sums to 0 and has norm d, so none of its components is below −d √((M − 1)/M).
Every component of the difference is therefore positive. The front is exactly an isometric copy
of S and has its homology:

- **Planar shapes (M = 3):** a disc, a ring (a 1-D loop), a figure eight, a disc with 1–6 holes,
  and 2–8 islands.
- **Spatial shapes (M = 4):** a ball, a shell (a cavity), a sphere and a torus. These give
  ground truth for H₂.

Positions are uniform in the box, so unlike IMOP, no part of the shape is favoured.

### The evolutionary loop

`core.EvolutionaryAlgorithm` implements one elitist generational loop:

```mermaid
flowchart TD
    Init["Sample, evaluate and rank P_0"] --> Start["Notify observers: on_start"]
    Start --> Stop{"Termination reached?"}
    Stop -->|"No"| Mating["Select matings from P_t"]
    Mating --> Variation["Crossover, mutation and evaluation<br/>Produce Q_t with lineage"]
    Variation --> Survival["Survival over P_t ∪ Q_t<br/>Select P_next"]
    Survival --> Record["Notify observers: on_generation<br/>GenerationRecord with generation = t + 1"]
    Record --> Advance["P_t becomes P_next; advance t"]
    Advance --> Stop
    Stop -->|"Yes"| Finish["Notify observers: on_finish"]
```

Here `P_next = P_{t+1}` and `Q_t` is produced from `P_t`. Generation 0 contains the initial
population only; record `g ≥ 1` describes `P_{g-1}`, `Q_{g-1}` and the survivors `P_g`.
This indexing is also used in snapshots and in the zigzag sequence below.

NSGA-II, NSGA-III and SMS-EMOA are the same loop with different strategies:

|                  | NSGA-II                                   | NSGA-III                                                                                    | SMS-EMOA                                                                      |
| ---------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Mating selection | binary tournament (rank, crowding)        | random                                                                                      | random                                                                        |
| Crossover        | SBX, η = 15, p = 0.9                      | SBX, η = 30, p = 1                                                                          | SBX, η = 15, p = 0.9                                                          |
| Mutation         | polynomial, η = 20, p = 1/n               | polynomial, η = 20, p = 1/n                                                                 | polynomial, η = 20, p = 1/n                                                   |
| Survival         | non-dominated sorting + crowding distance | non-dominated sorting + reference-point niching                                             | non-dominated sorting + least hypervolume contribution, removed one at a time |
| Population       | user defined                              | defaults to the smallest multiple of 4 ≥ number of Das–Dennis directions; can be overridden | user defined                                                                  |

SMS-EMOA is originally steady state (one offspring per iteration). Here it produces a whole
generation of offspring and then removes the least contributors of `P_t + Q_t` one by one, so its
generations line up with those of the NSGA variants (and with the zigzag `P_t → R_{t+1} ← P_{t+1}`).

**Why pymoo is used for parts of the loop and not for the whole run.** The study needs the
populations inside each generation (parents, offspring and survivors), which pymoo's
`minimize` does not expose as such. We therefore own the loop and the data it emits, and
delegate the numerically delicate pieces to pymoo through adapters
(`operators/variation.py`, `operators/survival.py`): its vectorised SBX/PM kernels and its
compiled non-dominated sorting, NSGA-III normalisation/niching and SMS-EMOA hypervolume
contributions. Only the adapters import
pymoo. A slow test checks that NSGA-II and NSGA-III are statistically equivalent to pymoo's native
implementations on DTLZ2.

**Populations are structures of arrays** (`X` of shape `(n, n_var)`, `F` of shape `(n, n_obj)`,
plus per-individual attribute arrays such as `rank`). Object orientation lives at the level of
components, while every numerical step stays vectorised. Arrays are read-only, so the same
population can be handed to any number of observers safely.

### Observers: where analyses plug in

Run-time instrumentation implements `AlgorithmObserver`, with `on_start`, `on_generation`
and `on_finish` hooks:

- `IndicatorObserver` computes IGD, IGD+, GD and hypervolume on the first front of the
  survivors, and the hypervolume of the offspring `Q_t` that produced the generation
  (`hv_offspring`, from generation 1 on, same reference point); it also computes the
  diversity metrics (`spacing` and `spread` on the first front, `mean_distance` on the
  survivors, all with objectives scaled by the ideal and nadir points, and
  `decision_inertia` on the variables scaled by the bounds), storing a value only where it is
  defined (e.g. at least two points);
- `SnapshotObserver` writes generation snapshots to Parquet;
- `ProgressObserver` streams progress and the current front.

Persistent homology and zigzag are already implemented as **offline analyses** over snapshots,
so changing their parameters does not require another evolutionary run. Observers remain the
extension point for computations that need to happen during evolution.

### Generation snapshots

Each execution attempt of a run has a directory `data/runs/<run-id>/attempt-<n>/` with
`meta.json` and `part-*.parquet` files (normally only `attempt-1`; see
[recovery](#recovery-of-lost-workers)). At generation `g ≥ 1`, there is one row per candidate
in `P_{g-1} ∪ Q_{g-1}`; at generation 0 there is one row per individual in `P_0`.
Selecting rows with `survived = true` reconstructs `P_g`.

| column                 | meaning                                                                |
| ---------------------- | ---------------------------------------------------------------------- |
| `generation`           | `g` (0 = initial population, otherwise the generation being produced)  |
| `individual_id`        | run-unique identity of the individual (schema 2)                       |
| `role`                 | 0 = parent pool `P_{g-1}` (or `P_0` at g = 0), 1 = offspring `Q_{g-1}` |
| `index`                | position within its role                                               |
| `survived`             | selected into `P_g` (all true at generation 0)                         |
| `rank`                 | non-domination rank in the survival (-1 if discarded)                  |
| `times_selected`       | number of matings the parent took part in                              |
| `parent_a`, `parent_b` | indices into `P_{g-1}` (offspring rows; -1 otherwise)                  |
| `mutated`              | whether mutation changed the offspring                                 |
| `x_0 … x_{n-1}`        | decision variables (optional)                                          |
| `f_0 … f_{m-1}`        | objectives                                                             |

Rows are buffered and flushed as zstd-compressed parts every few generations, so memory stays
bounded, and parts are renamed atomically so they can be read while the run is still going.
Storage is controlled per experiment (every N-th generation, `float32`, objectives only). For
example, NSGA-III on 3-objective DTLZ2 with 92 individuals, 250 generations, all variables in
`float64` takes about 3 MB per run on disk.

Reading a run in a notebook:

```python
from pathlib import Path

import pyarrow.dataset as ds

attempt = Path("data/runs/<run-id>/attempt-1")
parts = sorted(str(path) for path in attempt.glob("part-*.parquet"))
table = ds.dataset(parts, format="parquet").to_table()
df = table.to_pandas()          # or polars.from_arrow(table)
gen = df[df.generation == 100]
survivors = gen[gen.survived]    # P_100; gen also includes discarded candidates
```

Selecting only `part-*.parquet` excludes `meta.json` from the Arrow dataset. Use the current
attempt number reported by the API when reading a run that has been retried.

## Execution, progress and cancellation

```mermaid
sequenceDiagram
    actor Browser
    participant API as FastAPI
    participant DB as PostgreSQL
    participant Redis as Redis / RQ
    participant Worker as RQ worker
    participant Data as Shared data directory

    Browser->>API: POST /api/experiments
    API->>DB: Commit experiment and seeded run rows
    API->>Redis: Enqueue one job per run
    API-->>Browser: Experiment and run identifiers
    Browser->>API: Open experiment events WebSocket
    API->>Redis: Subscribe to experiment events
    Redis->>Worker: Deliver run attempt
    Worker->>DB: Atomically claim queued run
    loop While evolving
        Worker->>DB: Renew lease and store metrics/progress
        Worker->>Data: Flush snapshot parts atomically
        Worker->>Redis: Publish run progress
        Redis-->>API: Run event
        API-->>Browser: WebSocket event
    end
    Worker->>DB: Store final status if attempt still owns run
    Worker->>Redis: Publish run status
    Redis-->>API: Run event
    API-->>Browser: WebSocket event
```

1. `POST /api/experiments` stores the experiment and one row per run (seeds derived with
   `numpy.random.SeedSequence`), then enqueues one RQ job per run.
2. A worker claims the run atomically (`queued → running`) and executes it. Metric rows are
   written in batches; progress (generation and current first front) is published on Redis at
   most once every 250 ms and forwarded by the API to the browser over a WebSocket.
3. Cancellation is cooperative: the API sets a Redis flag, checked between generations with
   Redis reads throttled to at most one every 500 ms. A long generation can delay the stop;
   once cancellation is observed, the run stops cleanly and keeps its stored results.

## Recovery of lost workers

A worker that dies in the middle of a run (crash, OOM, container killed) cannot report it, so
ownership of a run is a **lease** held by an **attempt**:

```mermaid
stateDiagram-v2
    [*] --> queued: Experiment creates run
    queued --> running: Worker claims next attempt
    queued --> queued: Missing queue entry is re-enqueued
    queued --> cancelled: Cancel before claim
    running --> completed: Execution finishes
    running --> cancelled: Cooperative cancellation
    running --> failed: Execution error
    running --> queued: Lease expires and attempts remain
    running --> failed: Lease expires on final attempt
    completed --> [*]
    cancelled --> [*]
    failed --> [*]
```

- Claiming a queued run starts attempt _n_ (`attempt` column) and sets `heartbeat_at`. A thread
  in the worker renews the heartbeat every 5 s, independently of how long a generation takes.
- The `watchdog` service sweeps every 10 s. A running run whose heartbeat is older than 60 s
  lost its worker: its partial metrics and snapshots are discarded and it is queued again as
  attempt _n + 1_ (seeds are fixed, so the retry is reproducible). After 3 attempts the run is
  marked failed. A queued run whose job is missing from Redis (e.g. after a Redis restart) is
  simply enqueued again.
- **Fencing:** every write of a worker (metrics, progress, final status) only applies while the
  run is still owned by its attempt, and snapshots go to a per-attempt directory. A worker that
  was merely cut off also stops by itself after 30 s without a successful heartbeat, before the
  watchdog can hand the run over. A late or "zombie" worker therefore can never corrupt the retry.

Timings are configurable (`ESPHEA_HEARTBEAT_INTERVAL_SECONDS`, `ESPHEA_LEASE_TIMEOUT_SECONDS`,
`ESPHEA_MAX_RUN_ATTEMPTS`, `ESPHEA_WATCHDOG_INTERVAL_SECONDS`, `ESPHEA_ENQUEUE_GRACE_SECONDS`).
Missing queue entries are checked after the enqueue grace period (120 s by default). Pass
setting overrides into the backend containers' `environment` in Compose. Analyses use the same
lease and recovery mechanism; the diagram above shows the run lifecycle, including cancellation.

### Observing workers and the queue

The **Activity** page polls `GET /api/activity` every 2 s. PostgreSQL is the source of truth for
jobs; the queue says which worker holds each running job and where each waiting job stands. The
endpoint joins both (`services/activity.py`), so the page shows where they disagree:

- **Running jobs** with their progress, attempt, worker and lease health: _healthy_, _late_
  (three heartbeats missed) or _expired_ (the watchdog will hand the job to another attempt).
- **Waiting jobs**, grouped per experiment (runs) or per batch (analyses), with their place in
  the queue, retries after a lost worker, and jobs missing from the queue (re-enqueued by the
  watchdog after the grace period).
- **Workers** from the RQ registry. The job each worker holds is checked against the database:
  executing, claiming, ended, or _superseded_. Superseded means the job went to a new attempt,
  so the worker is presumed lost. RQ forgets a dead busy worker only when its registration
  expires (about 90 s). Its registration can also expire while the worker is alive, for
  example while the host is suspended. The worker then keeps taking jobs, but its state reads
  _unknown_ until its next job, and its host and counters stay missing until it restarts.
- **The watchdog**: after each sweep it writes its time and its recoveries (the last 50) to
  Redis (`esphea:watchdog*`). The page flags a watchdog that missed three sweeps.
- The counts of the queue registries, the 20 most recent failures, and the jobs finished in
  the last 24 hours.

If Redis is unreachable, the endpoint still answers with what the database knows.

## Persistent-homology analyses

Analyses are computed **offline** from the stored generations of a finished run, so the same run
can be analysed with different parameters without re-running the algorithm. They are leased jobs
like runs (same queue, heartbeats, fencing and watchdog recovery).

```mermaid
flowchart TD
    Snapshots["Completed run snapshots"] --> Select["Select objective-space point clouds"]
    Select --> Normalize["Apply configured normalisation"]
    Normalize --> Kind{"Analysis kind"}
    Kind -->|"topology"| Rips["Ripser<br/>Vietoris–Rips filtration per generation"]
    Rips --> Distances["GUDHI distances<br/>Persistence summaries and Hausdorff baseline"]
    Kind -->|"zigzag"| Zigzag["zzrips<br/>Inclusions across generations at fixed ε"]
    Zigzag --> Niches["Births/deaths by cause<br/>Representatives and H₀ trackers"]
    Kind -->|"morphism"| Morphism["zzrips<br/>Union and candidate zigzags at fixed ε"]
    Morphism --> Kernel["Kernel, image and cokernel<br/>of H(Wₜ) → H(Cₜ)"]
    Kernel --> Results
    Distances --> Results["Parquet results and metadata<br/>Isolated by analysis attempt"]
    Niches --> Results
    Results --> API["API queries, batch/group summaries<br/>Frontend Topology and Compare tabs"]
```

The following per-generation pipeline describes `kind: topology`; `kind: zigzag` and
`kind: morphism` use the cross-generation constructions in the next sections.

For every stored generation `g` an analysis computes:

1. the **point cloud** in objective space: the survivors `P_g` (default), the candidates
   `P_{g-1} ∪ Q_{g-1}` or the first front of `P_g`;
2. an optional **normalisation**: none (default), fixed (ideal → 0, nadir → 1, the same map for
   every generation) or min–max per generation (shape without scale);
3. the **Vietoris–Rips** persistence diagram (Ripser) of `H_0 … H_k` (k ≤ 2), with ε the
   maximum _edge length_, from 0 to the configurable `max_epsilon`. Features still alive at
   `max_epsilon` (always including the essential class of `H_0`) are truncated there, which keeps
   all distances finite; diagrams are only comparable for the same `max_epsilon`;
4. **distances between diagrams** (GUDHI: exact bottleneck and Wasserstein W₁ with the L∞ ground
   metric), per dimension, to the previous stored generation and to the final one, plus the
   **Hausdorff distance** between the clouds as the baseline of the stability theorem
   (`d_B(D(X), D(Y)) ≤ 2·d_H(X, Y)`);
5. summaries (number of bars, total persistence, persistent entropy) and, on request, the
   pairwise distance matrix of up to 100 generations.

Results live in `data/runs/<run-id>/analyses/<analysis-id>/attempt-<n>/` (`diagrams.parquet`,
`series.parquet`, `clouds.parquet`, optional `matrix.parquet`, `meta.json`). Betti curves are
derived from the diagrams on request. `GET /api/runs/{id}/epsilon-suggestion` reports the cloud
diameters and nearest-neighbour spacing of the run to help choosing `max_epsilon` (the suggested
value is the largest diameter, so every finite feature is captured).

Note on `H_0`: populations may contain identical individuals (clones), which merge at ε = 0;
β₀(0) therefore counts _distinct_ points.

### Zigzag persistence across generations

[zigzag-algorithms.md](zigzag-algorithms.md) gives the definitions, the pseudocode, the
correctness arguments and the complexity of everything in this section and the next.

A zigzag analysis follows the topology of the population _through_ the evolution, along the
sequence of inclusions

```mermaid
flowchart LR
    P0["P_0<br/>step 0"] -->|"variation"| R1["R_1<br/>step 1"]
    P1["P_1<br/>step 2"] -->|"selection inclusion"| R1
    P1 -->|"variation"| R2["R_2<br/>step 3"]
    P2["P_2<br/>step 4"] -->|"selection inclusion"| R2
    P2 --> More["…"]
```

For `rips`, `R_t = P_{t-1} ∪ Q_{t-1}`: it is the candidate set that produces `P_t`.
For `union`, `R_t = P_{t-1} ∪ P_t`. Arrows denote **set inclusions**: selection proceeds from
`R_t` to `P_t` in time, but its inclusion arrow points from `P_t` back into `R_t`.

Steps are numbered with `P_t` at step `2t` and `R_t` at step `2t − 1`. Every set is replaced by its
Vietoris–Rips complex at a **fixed scale ε** (up to five scales per analysis, H₀ … H₂).
Individuals keep their identity along the sequence (the `individual_id` of the snapshots, so
runs stored before schema 2 cannot be zigzagged, and every generation must be stored).
Normalisation must be `none` or the fixed `ideal_nadir` map; per-generation `min_max` scaling
would break the inclusions and is rejected for zigzag analyses.

**Complex at `R_t`.** `rips` (default) takes the Vietoris–Rips complex of every candidate;
`union` takes VR(P_{t-1} ∪ P_t), the subcomplex induced by the parents and the survivors, and
leaves out the offspring discarded at once (not even their vertices). The first zigzag records
what each generation builds and destroys, including the niches joined and the holes opened or
filled for a single step by candidates that selection rejects; the union zigzag
`P_{t-1} → P_{t-1} ∪ P_t ← P_t` follows the features of the populations themselves, since a class of
`P_{t-1}` and one of `P_t` are the same feature exactly when their images in VR(P_{t-1} ∪ P_t)
agree, whoever carries them. VR(P_{t-1}) ∪ VR(P_t) would not do: it lacks the edges from a
discarded parent to the offspring that replaces it, and a loop handed over between them would
split. The niche trackers see the same sets as the zigzag they are compared with. `bridge` and
`bridge_union` (a base joined by a spanning forest, with the H₀ of `rips`) are retired: analyses
stored with them still load, and new ones are rejected.

A bar is alive on steps `[birth, death − 1]`. Forward arrows only insert simplices (offspring)
and backward arrows only remove them (discarded individuals), so every event has a cause:

| event | on a forward arrow `P_{t-1} → R_t`              | on a backward arrow `R_t ← P_t`                      |
| ----- | ----------------------------------------------- | ---------------------------------------------------- |
| birth | **variation**: e.g. offspring found a new niche | **selection**: e.g. removing a bridge splits a niche |
| death | **variation**: e.g. offspring bridge two niches | **selection**: e.g. a niche is wiped out             |

The barcode is computed with [zzrips](../backend/zzrips/README.md), the platform's streaming
zigzag library (C++ with Python bindings). It holds only the complex of the current step, so
memory follows the largest `VR(R_t)` instead of the whole sequence. Its comparison with
Dionysus, FastZigzag and GUDHI is described in the
[zzrips benchmark README](../backend/zzrips/benchmarks/compare/README.md). It covers DTLZ2 runs
with 3, 5 and 10 objectives, with the same simplices for every engine and identical barcodes.
* **Dionysus' fast zigzag**, used before zzrips: zzrips is 3 to 8 times faster and uses 7 to
  18 times less memory.
* **10 objectives:** at the larger scales only zzrips finishes within 30 minutes and 24 GB.

The bars of zzrips are checked against Dionysus, the oracle of its tests. They are identical on
the stored runs of the study, in 184 run–scale–complex cases. Tests also check, on random sequences, that the number of bars alive
at every step equals the Betti numbers computed independently by Ripser, and the API reports
identities such as `β(R_t) = β(P_{t-1}) + births_var(t) − deaths_var(t)`.

**Representatives.** For the longest bars, the representative cycle at each step is stored
(as individual ids); for H₀ the API expands it to the ε-connected niche. They are zigzag
representatives (consecutive cycles homologous in the larger complex, with the right conditions
at birth and death), computed by a second pass over the zigzag, with no size limit; a scale
records why they were skipped only when they alone exceed the memory budget.

**Cost and memory.** Each scale may use 2 GiB; a scale that needs more fails with an explanation
(use a smaller scale or a lower dimension). There is no limit on the population size. Suggested
scales are 1, 1.5 and 2 × the median nearest-neighbour spacing of the _population_ `P_t` (the
spacing of `R_t` is dominated by offspring next to their parents and would isolate every
individual). With many objectives distances concentrate, and the number of simplices of a step
grows steeply with the scale: prefer scales close to the spacing. The hardest case measured, H₀–H₂
with every candidate in `R_t` on a five-objective NSGA-III run (population 1 820, 120 generations)
at a scale where a point has 56 neighbours on average, takes about an hour and 1 GB with the
representatives (2.8 M live simplices).

**Batches.** The same analysis can be queued for every finished run of an experiment; the batch
summary gives the median and quartiles across runs of the Betti numbers and of births and deaths
by cause, per generation, and the batch persistence diagram pools the bars of every run, counted
per (birth, death) step (runs of different lengths are cut to the shortest).

**Niche trackers.** At every scale the zigzag analysis also follows the H₀ niches with three
heuristic trackers (`esphea.topology.trackers`), stored as `trackers.parquet` (zigzag results
schema 2). They see the same niches as the zigzag and differ only in how they link them over
time:

| tracker | sees                       | rule                                                                              |
| ------- | -------------------------- | --------------------------------------------------------------------------------- |
| `t1`    | every `P_t` and `R_t`      | elder rule at merges, largest fragment keeps the bar at splits (tracking graphs)  |
| `t1o`   | every `P_t` and `R_t`      | as `t1`, but the fragment holding the oldest individual keeps the bar             |
| `t2`    | the populations `P_t` only | components matched through shared survivors, as cluster and community trackers do |

The comparison reports, per method, the number of bars, the long bars (alive at least
`long_lifetime` steps), lifetime quantiles and the share of the zigzag bars a tracker reproduces,
matched by step or by generation. Matching by generation counts `R_t` and `P_t` as generation `t`,
which removes the one-step offset of `t2`: it never sees `R_t`, so it dates births by offspring and
merges through offspring at `P_t`. Endpoints: `GET /api/analyses/{id}/zigzag/trackers/{method}/bars`,
`.../zigzag/trackers/comparison`, `GET /api/analysis-batches/{id}/tracker-comparison` and
`GET /api/experiments/{id}/analysis-groups/{key}/tracker-comparison` (per-run values). Results
written before the trackers existed answer 404 and are skipped in batches and groups; running the
analysis again computes them.

### Kept vs. discarded: the morphism between the two zigzags

The two complexes taken at `R_t` are nested: the union `W_t = VR(P_{t-1} ∪ P_t)` is the
subcomplex of `C_t = VR(R_t)` left when the offspring discarded at `t` are taken out, and both
zigzags share `VR(P_t)`. The inclusions commute, so they induce a morphism of zigzag modules
`φ`, the identity on every `P_t` and `φ_t: H(W_t) → H(C_t)` on every `R_t`. A morphism analysis
(`kind: morphism`, `esphea.topology.morphism`) computes, per scale and homology dimension:

- the barcodes of the union zigzag, of the zigzag of every candidate and of the image `im φ`
  (the features of the populations that survive with the discarded offspring present);
- per generation, the dimensions of `H(P_t)`, `H(W_t)` and `H(C_t)`, the rank of `φ_t`, its
  kernel (features of `W_t` that the discarded offspring fill or join), split into features of the
  parents and features the survivors carry on, and its cokernel (features only the discarded
  offspring create).

All of it but the union barcode comes from one Rips zigzag
`… VR(P_{t-1}) → W_t → C_t ← W_t ← VR(P_t) → …` (steps `4t − 3`, `4t − 2`, `4t − 1`, `4t`), the same
individuals with other lifespans. Both arrows into `C_t` are the same map `φ_t`, so a bar through
`C_t` holds both copies of `W_t` or is the one-step bar `[C_t, C_t]`. Restricted to the steps of
`P_t` and `C_t`, the bars are the candidate barcode; without the one-step bars they are the image
barcode; the one-step bars count the cokernel and the bars that die entering `C_t` the kernel. The
tests check this against direct computations (the barcodes of both zigzags, Ripser's Betti
numbers and the filtration `W_t ⊆ C_t` at every generation). Kernel and cokernel are zero on every
`P_t`, so they have no long bars: what the discarded offspring do shows as one-generation kernel
and cokernel classes, and as the splits of union bars in the image.

Results (`bars.parquet` with a `module` column, `diamond.parquet` with the bars of that zigzag,
`pointwise.parquet`) are read through `GET /api/analyses/{id}/morphism/bars`, `.../pointwise` and
`.../summary` (shares of kernel and cokernel, long bars per barcode), and across a batch through
`GET /api/analysis-batches/{id}/morphism-summary` (quartiles per generation and every run's
summary). Groups of morphism analyses are compared by the per-run totals of the kernel and the
cokernel.

**Groups and comparison.** `GET /api/experiments/{id}/analysis-groups` groups an experiment's
analyses (any kind) by configuration, keeping the newest completed analysis of each run.
Settings that only change what is stored (`distance_matrix`, `representatives`) are left out of
the group key, which is a hash of the configuration alone: the same configuration has the same
key in every experiment. `GET .../analysis-groups/{key}/summary` gives, per generation, the
median and quartiles across runs of every summarised series (barcode summaries and distances, or
zigzag Betti numbers and events, or the pointwise fields of a morphism), plus the spread of the
per-run totals of the zigzag events and of the kernel and cokernel.
The _Compare_ page uses them to set experiments side by side: it picks by default the
configuration shared by most selected experiments, warns when the compared analyses differ in
normalisation, point cloud or scale, and can queue the same configuration for the experiments
that lack it. Summaries are only comparable within one scale and one objective space, so a fixed
normalisation (`ideal_nadir`) and equal ε are the meaningful setting across experiments.

Analyses run in a **supervised child process** (`spawn`): native code such as Ripser holds
the GIL for long stretches, so the parent process keeps the lease heartbeat alive, relays
progress and terminates the child if the lease is lost.

## Frontend

React + TypeScript (strict) + Vite, with Mantine for components, TanStack Query for server
state and Plotly for scientific charts (loaded lazily).

- API types are generated from the backend's OpenAPI document (`make openapi`), so the
  contract is checked at compile time.
- Configuration is validated by the server: the editor sends every change (debounced) to
  `POST /api/experiments/preview`, which returns derived quantities or field-level errors.
- With four objectives, the objective space is drawn either in parallel coordinates or in 3-D,
  on the hyperplane orthogonal to (1, 1, 1, 1) (`hyperplaneCoordinates`, the basis of TOPO).
  The 3-D view is the default for TOPO, whose fronts keep their exact shape there.
- The tab of an experiment page is kept in the URL (`?tab=runs`, `?tab=topology`, ...), so the
  Activity page links each job to the tab where its results appear.
- Chart colours come from a palette validated for colour-vision deficiency in both themes.
  Identity is never colour alone (filled = survived, open = discarded; legends everywhere).

## Extending

**A new problem.** Subclass `core.Problem` (vectorised `_evaluate`), and implement
`KnownParetoFront` if the front is known (enables IGD/IGD+/GD/HV). Add a config model in
`experiments/config.py` to the `ProblemConfig` discriminated union (on `name`), register a
builder in `experiments/registry.py` and list its defaults in the API catalog. The ZDT
problems (`problems/zdt.py`) show the pattern for a family: a base class holds the shared
structure `f_2 = g * h` and extracts the front numerically, so each member only defines `g`
and `h`.

**A new algorithm.** Compose `core.EvolutionaryAlgorithm` with existing or new strategies
(`MatingSelection`, `Crossover`, `Mutation`, `Survival`). Add its config model to the
`AlgorithmConfig` union and register a builder.

**A new analysis per generation.** Implement an `AlgorithmObserver` and add it in
`experiments/runner.py`. It receives every `GenerationRecord`.

**A new offline analysis.** Add a validated configuration to `topology/config.py`, implement
`AnalysisRunner` in `topology/runners.py` and register it in `default_runners()`. Add its result
storage and API queries following the existing topology or zigzag analyses. This route reuses
stored snapshots, supervised execution, leases and watchdog recovery.

After changing API models, run `make openapi` to regenerate the frontend types.

## Supply-chain policy

- Python dependencies are resolved by `uv` with `exclude-newer` (no release younger than the
  cut-off date) and locked with hashes (`backend/uv.lock`).
- npm dependencies were resolved with `npm install --before=<date>` and are installed with
  `npm ci` from the lockfile (`frontend/package-lock.json`, integrity hashes).
- Package names, maintainers and source repositories are verified on PyPI/npm before adding a
  dependency.
- Docker base images and GitHub Actions are pinned by digest/commit SHA.
