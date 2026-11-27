"""Random zigzags, brute-force complexes and linear algebra over Z/2 for the tests."""

import collections
import itertools
from collections.abc import Iterable, Sequence

import numpy as np

Simplex = tuple[int, ...]


def evolutionary_lifespans(
    rng: np.random.Generator, n: int, n_generations: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Lifespans shaped like P_0 -> R_1 <- P_1 -> ...: points arrive on R steps (odd) or at 0,
    and leave after an R step or stay to the end, so every transition only inserts or removes."""
    n_steps = 2 * n_generations + 1
    first = np.zeros(n, np.int32)
    last = np.zeros(n, np.int32)
    for i in range(n):
        f = 0 if rng.random() < 0.3 else int(2 * rng.integers(1, n_generations + 1) - 1)
        ends = [s for s in range(max(f, 1), n_steps) if s % 2 == 1] + [n_steps - 1]
        first[i], last[i] = f, int(rng.choice(ends))
    return first, last, n_steps


def rips_simplices(
    points: np.ndarray, first: np.ndarray, last: np.ndarray, epsilon: float, top: int
) -> list[tuple[Simplex, int, int]]:
    """Every simplex of the Rips zigzag up to dimension ``top`` with its lifespan."""
    n = len(points)
    close = np.linalg.norm(points[:, None] - points[None], axis=2) <= epsilon
    out: list[tuple[Simplex, int, int]] = []

    def extend(clique: Simplex, candidates: list[int]) -> None:
        for j, v in enumerate(candidates):
            simplex = (*clique, v)
            start = max(int(first[u]) for u in simplex)
            end = min(int(last[u]) for u in simplex)
            if start <= end:
                out.append((simplex, start, end))
                if len(simplex) <= top:
                    extend(simplex, [w for w in candidates[j + 1 :] if close[v, w]])

    for i in range(n):
        out.append(((i,), int(first[i]), int(last[i])))
        if top > 0:
            extend((i,), [w for w in range(i + 1, n) if close[i, w]])
    return out


def dionysus_bars(
    simplices: Sequence[tuple[Simplex, int, int]], n_steps: int, max_dim: int
) -> collections.Counter[tuple[int, int, int]]:
    """Bars of Dionysus' fast zigzag (the oracle), as (dimension, birth, death) counts."""
    import dionysus  # noqa: PLC0415

    cone = dionysus.fast_zigzag(
        [list(s) for s, _, _ in simplices], [[a, b + 1] for _, a, b in simplices]
    )
    diagrams = dionysus.init_zigzag_diagrams(dionysus.homology_persistence(cone), cone)
    bars: collections.Counter[tuple[int, int, int]] = collections.Counter()
    for dim in range(min(max_dim + 1, len(diagrams))):
        for diagram in diagrams[dim].values():
            for p in diagram:
                death = n_steps if np.isinf(p.death) else min(int(p.death), n_steps)
                bars[(dim, int(p.birth), death)] += 1
    return bars


def as_counter(barcode: object) -> collections.Counter[tuple[int, int, int]]:
    return collections.Counter(
        zip(
            barcode.dimension.tolist(),  # type: ignore[attr-defined]
            barcode.birth.tolist(),  # type: ignore[attr-defined]
            barcode.death.tolist(),  # type: ignore[attr-defined]
            strict=True,
        )
    )


def complex_at(simplices: Iterable[tuple[Simplex, int, int]], step: int) -> set[Simplex]:
    return {s for s, a, b in simplices if a <= step <= b}


def boundary(simplex: Simplex) -> list[Simplex]:
    return [simplex[:i] + simplex[i + 1 :] for i in range(len(simplex))] if len(simplex) > 1 else []


def chain_boundary(chain: Iterable[Simplex]) -> set[Simplex]:
    out: set[Simplex] = set()
    for s in chain:
        out ^= set(boundary(s))
    return out


class Span:
    """Span over Z/2 of sets of simplices (Gaussian elimination on bit masks)."""

    def __init__(self) -> None:
        self._index: dict[Simplex, int] = {}
        self._pivots: dict[int, int] = {}

    def _mask(self, chain: Iterable[Simplex]) -> int:
        mask = 0
        for s in chain:
            mask ^= 1 << self._index.setdefault(s, len(self._index))
        return mask

    def _reduce(self, mask: int) -> int:
        while mask:
            top = mask.bit_length() - 1
            pivot = self._pivots.get(top)
            if pivot is None:
                return mask
            mask ^= pivot
        return 0

    def add(self, chain: Iterable[Simplex]) -> None:
        mask = self._reduce(self._mask(chain))
        if mask:
            self._pivots[mask.bit_length() - 1] = mask

    def contains(self, chain: Iterable[Simplex]) -> bool:
        return self._reduce(self._mask(chain)) == 0


def boundaries_of(complex_: set[Simplex], dim: int) -> Span:
    span = Span()
    for s in complex_:
        if len(s) == dim + 2:
            span.add(boundary(s))
    return span


def check_representative(
    simplices: Sequence[tuple[Simplex, int, int]],
    n_steps: int,
    dim: int,
    birth: int,
    death: int,
    segments: Sequence[object],
) -> None:
    """Asserts that the segments are a zigzag representative of the bar (dim, birth, death)."""
    cycles: dict[int, set[Simplex]] = {}
    expected = birth
    for seg in segments:
        assert seg.start == expected, "segments must be contiguous"  # type: ignore[attr-defined]
        for t in range(seg.start, seg.end + 1):  # type: ignore[attr-defined]
            cycles[t] = set(seg.simplices)  # type: ignore[attr-defined]
        expected = seg.end + 1  # type: ignore[attr-defined]
    assert expected == death, "segments must cover the bar"
    window = range(max(0, birth - 1), min(n_steps, death + 1))
    complexes = {t: complex_at(simplices, t) for t in window}
    for t, z in cycles.items():
        assert z, f"empty cycle at step {t}"
        assert all(len(s) == dim + 1 for s in z)
        assert z <= complexes[t], f"cycle outside the complex at step {t}"
        assert not chain_boundary(z), f"not a cycle at step {t}"
        assert not boundaries_of(complexes[t], dim).contains(z), f"a boundary at step {t}"
    for t in range(birth, death - 1):
        larger = complexes[t] | complexes[t + 1]
        assert boundaries_of(larger, dim).contains(cycles[t] ^ cycles[t + 1]), (
            f"steps {t} and {t + 1} are not homologous"
        )
    if birth > 0:
        before, at = complexes[birth - 1], complexes[birth]
        if before <= at:  # born by an insertion: not in the image of the previous step
            span = boundaries_of(at, dim)
            for s in before:
                if len(s) == dim + 1:
                    span.add([s])
            assert not span.contains(cycles[birth]), "born by insertion but in the image"
        else:  # born by a removal: in the kernel
            assert boundaries_of(before, dim).contains(cycles[birth]), "not in the kernel"
    if death < n_steps:
        at, after = complexes[death - 1], complexes[death]
        if at <= after:  # dies by an insertion: becomes a boundary
            assert boundaries_of(after, dim).contains(cycles[death - 1]), "does not die"
        else:  # dies by a removal: not in the image of the next step
            span = boundaries_of(at, dim)
            for s in after:
                if len(s) == dim + 1:
                    span.add([s])
            assert not span.contains(cycles[death - 1]), "dies by removal but in the image"


def all_faces(simplex: Simplex) -> list[Simplex]:
    return [c for k in range(1, len(simplex) + 1) for c in itertools.combinations(simplex, k)]
