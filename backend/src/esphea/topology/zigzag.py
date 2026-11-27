"""Zigzag persistent homology of an evolving population.

The zigzag of a run is the sequence of inclusions

    P_0 -> R_1 <- P_1 -> R_2 <- P_2 -> ... <- P_T,   R_t = P_{t-1} + Q_t,

numbered by *steps* ``k``: ``P_0`` is step 0, ``R_t`` step ``2t - 1`` and ``P_t``
step ``2t``. Every set is turned into its Vietoris-Rips complex at a fixed scale
``epsilon`` (edge length), and individuals keep their identity along the
sequence, so the complexes are nested exactly like the sets.

A bar is alive on the steps ``[birth, death - 1]``. Because forward arrows only
insert simplices (offspring) and backward arrows only remove them (discarded
individuals), every birth and death has a cause:

* born on an ``R`` step: created by **variation** (offspring), e.g. a new niche;
* born on a ``P`` step: created by **selection** (removal), e.g. a split;
* dies entering an ``R`` step: killed by **variation**, e.g. offspring bridging niches;
* dies entering a ``P`` step: killed by **selection**, e.g. a niche wiped out.

The complex taken at ``R_t`` is either

* ``rips``: ``VR(R_t)``, every candidate. The zigzag records what each generation
  builds and destroys, including the niches joined and the holes filled or opened by
  offspring that selection discards at once; or
* ``union``: ``VR(P_{t-1} + P_t)``, the parents and the survivors, which leaves out the
  offspring discarded at ``t``. This is the union zigzag
  ``P_{t-1} -> P_{t-1} + P_t <- P_t``: it follows the features of the populations
  themselves, whatever individuals carry them, since a class of ``P_{t-1}`` and one of
  ``P_t`` are the same feature exactly when their images in ``VR(P_{t-1} + P_t)`` agree.
  Its causes refer to the survivors: a birth on an ``R`` step is a feature that a
  surviving offspring creates.

``VR(P_{t-1} + P_t)`` is the subcomplex of ``VR(R_t)`` induced by the parents and the
survivors, not the union of the two complexes ``VR(P_{t-1}) + VR(P_t)``, which would
also drop the edges from a discarded parent to the offspring that replaces it: a loop
handed over from one to the other would split.

``bridge`` and ``bridge_union`` name retired complexes (a base joined by a spanning
forest of the other edges of ``VR(R_t)``, with the ``H_0`` of ``rips``); they are kept
only to read the analyses stored with them.

Computed with zzrips, a streaming zigzag algorithm that holds only the complex of the
current step: memory follows the largest ``VR(R_t)``, not the whole sequence. Its bars
agree with Dionysus' fast zigzag (Dey and Hou, 2022), which computed them before.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from scipy.spatial import cKDTree

import zzrips
from esphea.core.types import BoolArray, FloatArray, IntArray
from esphea.experiments.storage import SnapshotReader
from esphea.topology.clouds import Normalizer

DEFAULT_MAX_BYTES = 2 << 30
"""Memory allowed for the zigzag of one scale."""


class Cause(StrEnum):
    INITIAL = "initial"  # present in P_0
    VARIATION = "variation"  # forward arrow P_{t-1} -> R_t (offspring inserted)
    SELECTION = "selection"  # backward arrow R_t <- P_t (individuals removed)
    END = "end"  # still alive in P_T


class MiddleComplex(StrEnum):
    """Complex taken at every ``R_t`` (``P_t`` is always the Vietoris-Rips complex of ``P_t``)."""

    RIPS = "rips"  # VR(R_t)
    UNION = "union"  # VR(P_{t-1} + P_t): the offspring discarded at t are left out
    # retired bridge complexes, kept only to read the analyses stored with them
    BRIDGE = "bridge"
    BRIDGE_UNION = "bridge_union"

    @property
    def retired(self) -> bool:
        return self in (MiddleComplex.BRIDGE, MiddleComplex.BRIDGE_UNION)


class SimplexBudgetExceededError(ValueError):
    """The zigzag would need more memory (or, for ``zigzag_complex``, simplices) than allowed."""


def step_of_r(generation: int) -> int:
    return 2 * generation - 1


def step_of_p(generation: int) -> int:
    return 2 * generation


def step_generation(step: int) -> int:
    """Generation of the set at ``step`` (``R_t`` and ``P_t`` both belong to ``t``)."""
    return (step + 1) // 2


def is_r_step(step: int) -> bool:
    return step % 2 == 1


def discarded_offspring(first: IntArray, last: IntArray) -> BoolArray:
    """Which individuals are offspring discarded on the ``R`` step they were created in."""
    discarded: BoolArray = (first == last) & (first % 2 == 1)
    return discarded


def complex_members(first: IntArray, last: IntArray, step: int, middle: MiddleComplex) -> IntArray:
    """Individuals that are vertices of the complex taken at ``step``.

    The ``union`` complex at ``R_t`` leaves out the offspring discarded at ``t``.
    """
    present = (first <= step) & (last >= step)
    if middle == MiddleComplex.UNION:
        present &= ~discarded_offspring(first, last)
    return np.flatnonzero(present)


@dataclass(frozen=True, slots=True)
class ZigzagSequence:
    """Individuals of a run with the contiguous range of steps they are present in.

    Attributes:
        points: Objective vectors, one row per run-unique individual id.
        first: First step each individual is present in.
        last: Last step each individual is present in.
        n_generations: ``T`` (the sequence ends with ``P_T``).
    """

    points: FloatArray
    first: IntArray
    last: IntArray
    n_generations: int

    @property
    def n_steps(self) -> int:
        return 2 * self.n_generations + 1

    def members(self, step: int) -> IntArray:
        return np.flatnonzero((self.first <= step) & (self.last >= step))

    def vertices(self, step: int, middle: MiddleComplex) -> IntArray:
        """Members that are vertices of the complex taken at ``step`` (see ``complex_members``)."""
        return complex_members(self.first, self.last, step, middle)

    @classmethod
    def from_snapshots(cls, reader: SnapshotReader, normalizer: Normalizer) -> "ZigzagSequence":
        """Build from snapshots stored at every generation with individual ids."""
        if not reader.has_individual_ids:
            raise ValueError(
                "this run was stored without individual identities; run it again to analyse it"
            )
        generations = reader.generations()
        if generations != list(range(len(generations))):
            raise ValueError("the zigzag needs every generation stored (snapshot every 1)")
        points: dict[int, FloatArray] = {}
        first: dict[int, int] = {}
        last: dict[int, int] = {}
        for snapshot in reader.iter_generations():
            g = snapshot.generation
            population, offspring = snapshot.population, snapshot.offspring
            assert population.ids is not None
            if offspring is None:  # P_0
                for i, f in zip(population.ids.tolist(), population.F, strict=True):
                    points[i], first[i], last[i] = f, 0, 0
                continue
            assert offspring.ids is not None
            for i, f in zip(offspring.ids.tolist(), offspring.F, strict=True):
                points[i], first[i] = f, step_of_r(g)
            ids = np.concatenate((population.ids, offspring.ids)).tolist()
            survived = np.concatenate((population.survived, offspring.survived)).tolist()
            for i, kept in zip(ids, survived, strict=True):
                last[i] = step_of_p(g) if kept else step_of_r(g)
        n_ids = max(points) + 1
        if len(points) != n_ids:
            raise ValueError("individual ids are not contiguous")
        order = range(n_ids)
        return cls(
            points=normalizer.transform(np.array([points[i] for i in order])),
            first=np.array([first[i] for i in order], dtype=np.intp),
            last=np.array([last[i] for i in order], dtype=np.intp),
            n_generations=len(generations) - 1,
        )


def zigzag_complex(
    sequence: ZigzagSequence,
    epsilon: float,
    max_dimension: int,
    *,
    max_simplices: int,
    middle: MiddleComplex = MiddleComplex.RIPS,
    should_stop: Callable[[], bool] = lambda: False,
) -> tuple[list[list[int]], list[list[int]]]:
    """Simplices of the zigzag of Vietoris-Rips complexes and their presence times.

    An explicit enumeration of the whole sequence, kept as a reference for tests and studies
    (``compute_zigzag`` streams the complexes instead). Every set of the sequence is
    contained in some ``R_t``, so the simplices are enumerated per ``R_t`` (cliques of the
    epsilon-neighbourhood graph up to ``max_dimension + 1``) over the vertices of the
    complex taken there. A simplex is
    present while all its vertices are, i.e. on ``[max first, min last]``, returned as
    ``[insert, remove)``. The ``union`` complex has no simplex through an
    offspring discarded at once, not even its vertex.
    """
    if middle.retired:
        raise ValueError(f"the '{middle}' complex was retired; use 'rips' or 'union'")
    seen: dict[tuple[int, ...], None] = {}
    for generation in range(1, sequence.n_generations + 1):
        if should_stop():
            raise InterruptedError("the zigzag analysis was asked to stop")
        ids = sequence.vertices(step_of_r(generation), middle)
        pairs = cKDTree(sequence.points[ids]).query_pairs(epsilon, output_type="ndarray")
        cliques = [tuple(sorted((int(ids[a]), int(ids[b])))) for a, b in pairs]
        neighbours: dict[int, set[int]] = {}
        for a, b in cliques:
            neighbours.setdefault(a, set()).add(b)
            neighbours.setdefault(b, set()).add(a)
        for size in range(2, max_dimension + 3):
            if size > 2:  # extend (size-1)-cliques by a common neighbour above their last vertex
                cliques = [
                    (*clique, v)
                    for clique in cliques
                    for v in set.intersection(*(neighbours[u] for u in clique))
                    if v > clique[-1]
                ]
            for clique in cliques:
                seen[clique] = None
            if len(seen) > max_simplices:
                raise SimplexBudgetExceededError(
                    f"more than {max_simplices:,} simplices at epsilon {epsilon:g}: "
                    "use a smaller epsilon or a lower homology dimension"
                )
    left_out = (
        discarded_offspring(sequence.first, sequence.last)
        if middle == MiddleComplex.UNION
        else np.zeros(sequence.points.shape[0], dtype=np.bool_)
    )
    vertices = np.flatnonzero(~left_out).tolist()
    simplices: list[list[int]] = [[v] for v in vertices]
    times: list[list[int]] = [[int(sequence.first[v]), int(sequence.last[v]) + 1] for v in vertices]
    for simplex in seen:
        start = int(max(sequence.first[v] for v in simplex))
        end = int(min(sequence.last[v] for v in simplex))
        if start <= end:
            simplices.append(list(simplex))
            times.append([start, end + 1])
    return simplices, times


@dataclass(frozen=True, slots=True)
class ZigzagBar:
    """A feature alive on steps ``[birth, death - 1]`` (``death = n_steps``: alive at the end)."""

    dimension: int
    birth: int
    death: int
    kind: str  # interval type of Dionysus: "cc", "co", "oc" or "oo" (see _kind)
    birth_cause: Cause
    death_cause: Cause

    @property
    def lifetime(self) -> int:
        """Number of steps the feature is alive in."""
        return self.death - self.birth


@dataclass(frozen=True, slots=True)
class RepresentativeSegment:
    """Representative cycle of a bar, constant on steps ``[start, end]``."""

    start: int
    end: int
    simplices: tuple[tuple[int, ...], ...]  # vertices are individual ids


@dataclass(slots=True)
class ZigzagResult:
    epsilon: float
    n_steps: int
    n_simplices: int = 0  # simplices of the whole zigzag (each counted once)
    middle: MiddleComplex = MiddleComplex.RIPS
    bars: list[ZigzagBar] = field(default_factory=list)
    # why representatives were not extracted (None when they were, or none were asked for)
    representatives_skipped: str | None = None
    # index into ``bars`` -> representative segments (empty if unavailable)
    representatives: dict[int, list[RepresentativeSegment]] = field(default_factory=dict)


def birth_cause_of(step: int) -> Cause:
    """Cause of a birth on ``step``: offspring inserted on ``R`` steps, removals on ``P`` steps."""
    if step == 0:
        return Cause.INITIAL
    return Cause.VARIATION if is_r_step(step) else Cause.SELECTION


def death_cause_of(step: int, n_steps: int) -> Cause:
    """Cause of a death entering ``step`` (``END`` for a bar alive at the end)."""
    if step >= n_steps:
        return Cause.END
    return Cause.VARIATION if is_r_step(step) else Cause.SELECTION


def _kind(birth: Cause, death: Cause) -> str:
    """Interval type, as Dionysus names it: closed at an insertion birth, open at a removal
    birth; open at an insertion death, closed at a removal death or at the end."""
    opening = "o" if birth == Cause.SELECTION else "c"
    closing = "o" if death == Cause.VARIATION else "c"
    return opening + closing


def compute_zigzag(
    sequence: ZigzagSequence,
    epsilon: float,
    max_dimension: int,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    middle: MiddleComplex = MiddleComplex.RIPS,
    representatives: int = 0,
    should_stop: Callable[[], bool] = lambda: False,
    max_simplices: int | None = None,
) -> ZigzagResult:
    """Zigzag barcodes of ``H_0 .. H_max_dimension`` at scale ``epsilon``.

    ``middle`` is the complex taken at every ``R_t`` (see the module docstring).
    ``representatives`` is the number of longest bars per dimension (alive on at
    least two steps) whose representative cycles are extracted. ``max_bytes`` bounds the
    memory of the computation; representatives are skipped (and the barcode kept) when
    only they do not fit. ``max_simplices`` is ignored: it bounded the explicit complexes
    of the previous implementation and is accepted so that older callers still run.
    """
    del max_simplices
    if middle.retired:
        raise ValueError(f"the '{middle}' complex was retired; use 'rips' or 'union'")
    n_steps = sequence.n_steps
    keep = (
        ~discarded_offspring(sequence.first, sequence.last)
        if middle == MiddleComplex.UNION
        else np.ones(sequence.points.shape[0], dtype=np.bool_)
    )
    individuals = np.flatnonzero(keep)

    def stop(step: int, total: int) -> bool:
        return should_stop()

    def run(count: int) -> zzrips.Barcode:
        try:
            return zzrips.rips_zigzag(
                sequence.points[individuals],
                sequence.first[individuals],
                sequence.last[individuals],
                epsilon,
                max_dimension,
                n_steps=n_steps,
                representatives=count,
                min_representative_lifetime=2,
                max_bytes=max_bytes,
                callback=stop,
            )
        except InterruptedError as error:
            raise InterruptedError("the zigzag analysis was asked to stop") from error

    skipped: str | None = None
    try:
        barcode = run(representatives)
    except zzrips.MemoryBudgetExceededError as error:
        if representatives == 0:
            raise SimplexBudgetExceededError(f"{error} (epsilon {epsilon:g})") from error
        try:
            barcode = run(0)
        except zzrips.MemoryBudgetExceededError as again:
            raise SimplexBudgetExceededError(f"{again} (epsilon {epsilon:g})") from again
        skipped = f"representatives need more memory than allowed ({error})"

    stats = barcode.stats
    result = ZigzagResult(
        epsilon=epsilon,
        n_steps=n_steps,
        n_simplices=int(stats["simplices"] + stats["certified"] + stats["forgotten"]),
        middle=middle,
        representatives_skipped=skipped,
    )
    for dimension, birth, death in zip(
        barcode.dimension.tolist(), barcode.birth.tolist(), barcode.death.tolist(), strict=True
    ):
        birth_cause, death_cause = birth_cause_of(birth), death_cause_of(death, n_steps)
        result.bars.append(
            ZigzagBar(
                dimension=dimension,
                birth=birth,
                death=death,
                kind=_kind(birth_cause, death_cause),
                birth_cause=birth_cause,
                death_cause=death_cause,
            )
        )
    for index, segments in barcode.representatives.items():
        result.representatives[index] = [
            RepresentativeSegment(
                segment.start,
                segment.end,
                tuple(tuple(int(individuals[v]) for v in simplex) for simplex in segment.simplices),
            )
            for segment in segments
        ]
    return result


def epsilon_components(
    points: FloatArray, members: IntArray, epsilon: float, seeds: set[int]
) -> IntArray:
    """Members connected (within ``epsilon`` steps) to any of the ``seeds`` individuals."""
    index = {int(m): i for i, m in enumerate(members)}
    pairs = cKDTree(points[members]).query_pairs(epsilon, output_type="ndarray")
    neighbours: dict[int, list[int]] = {}
    for a, b in pairs:
        neighbours.setdefault(int(a), []).append(int(b))
        neighbours.setdefault(int(b), []).append(int(a))
    frontier = [index[s] for s in seeds if s in index]
    reached = set(frontier)
    while frontier:
        node = frontier.pop()
        for other in neighbours.get(node, []):
            if other not in reached:
                reached.add(other)
                frontier.append(other)
    return np.sort(members[sorted(reached)]).astype(np.intp)
