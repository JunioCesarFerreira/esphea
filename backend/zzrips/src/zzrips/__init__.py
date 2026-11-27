"""Streaming zigzag persistent homology of Vietoris-Rips complexes of points with lifespans.

A *zigzag* is a sequence of simplicial complexes ``K_0, K_1, ..., K_{n-1}`` in which each complex
contains the next one or is contained in it. zzrips computes its barcode over Z/2: every bar is a
homology class alive on the steps ``birth .. death - 1`` (``death == n_steps`` when it is alive at
the end).

Two inputs are accepted:

* :func:`rips_zigzag`: points with lifespans. Point ``i`` is present on the steps
  ``first[i] .. last[i]``, and the complex at a step is the Vietoris-Rips complex at a fixed scale
  of the points present there;
* :func:`zigzag`: explicit simplices with lifespans (a simplex may come back after it left).

Between two steps, the simplices that leave are removed before the ones that arrive are inserted,
so the zigzag passes through the intersection of the two complexes.

The computation streams the sequence: memory grows with the largest complex of a step, not with the
whole sequence. Bars are exact (they agree with Dionysus' fast zigzag), and representatives are
zigzag representatives: one cycle per step, consecutive cycles homologous in the larger complex.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from zzrips import _core
from zzrips._representatives import Segment, histories, plan, rewrite

__all__ = [
    "DEFAULT_MAX_BYTES",
    "MAX_DIMENSION",
    "Barcode",
    "MemoryBudgetExceededError",
    "Representative",
    "rips_zigzag",
    "zigzag",
]

MAX_DIMENSION: int = _core.MAX_DIMENSION
DEFAULT_MAX_BYTES = 4 << 30
MemoryBudgetExceededError = _core.MemoryBudgetExceededError
"""Raised (a ``MemoryError``) when a computation would need more than ``max_bytes``."""

Callback = Callable[[int, int], bool | None]
"""Called as ``callback(step, n_steps)`` after every step, and during long steps with the last
finished step; returning True stops the computation with ``InterruptedError``."""


@dataclass(frozen=True, slots=True)
class Representative:
    """Cycle of a bar on the steps ``start .. end``; simplices are tuples of vertex ids."""

    start: int
    end: int
    simplices: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class Barcode:
    """Bars of a zigzag, sorted by dimension, birth and death.

    Attributes:
        n_steps: Length of the zigzag.
        dimension, birth, death: One entry per bar; a bar is alive on ``birth .. death - 1``.
        representatives: Bar index -> representative cycles, step range by step range.
        stats: Counters of the computation (simplices held, peak memory, shortcuts taken...).
    """

    n_steps: int
    dimension: NDArray[np.int32]
    birth: NDArray[np.int32]
    death: NDArray[np.int32]
    representatives: dict[int, list[Representative]] = field(default_factory=dict)
    stats: dict[str, Any] = field(default_factory=dict)
    _ids: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, np.int64), repr=False)

    def __len__(self) -> int:
        return len(self.birth)

    @property
    def lifetime(self) -> NDArray[np.int32]:
        """Number of steps each bar is alive in."""
        lifetime: NDArray[np.int32] = self.death - self.birth
        return lifetime

    def longest(self, count: int, *, min_lifetime: int = 1) -> list[int]:
        """Indices of the ``count`` longest bars of each dimension (ties: earliest birth first)."""
        chosen: list[int] = []
        for dim in np.unique(self.dimension).tolist():
            index = np.flatnonzero((self.dimension == dim) & (self.lifetime >= min_lifetime))
            order = np.lexsort((self.birth[index], -self.lifetime[index]))
            chosen.extend(index[order[:count]].tolist())
        return sorted(chosen)


def rips_zigzag(
    points: ArrayLike,
    first: ArrayLike,
    last: ArrayLike,
    epsilon: float,
    max_dimension: int = 1,
    *,
    n_steps: int | None = None,
    representatives: int | Sequence[int] = 0,
    min_representative_lifetime: int = 1,
    max_bytes: int = DEFAULT_MAX_BYTES,
    callback: Callback | None = None,
    shortcuts: bool = True,
) -> Barcode:
    """Zigzag barcode of the Vietoris-Rips complexes of points with lifespans.

    Args:
        points: ``(n, m)`` coordinates.
        first, last: Steps each point is present on (``first[i] .. last[i]``).
        epsilon: Scale: two points are joined when their Euclidean distance is at most epsilon.
        max_dimension: Highest homology dimension (simplices up to ``max_dimension + 1``).
        n_steps: Length of the zigzag (default: ``max(last) + 1``).
        representatives: The number of longest bars per dimension, or the indices of the bars,
            whose representatives are computed (this runs the zigzag a second time).
        min_representative_lifetime: Bars alive on fewer steps get no representative (with a
            number of bars).
        max_bytes: Memory budget; ``MemoryBudgetExceededError`` beyond it.
        callback: See ``Callback``.
        shortcuts: Leave out the top-dimensional simplices proven unnecessary and insert
            elementary expansions at once (exact; only disabled to test the plain algorithm).
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    if pts.ndim != 2:
        raise ValueError("points must be a two-dimensional array")
    starts, ends, steps = _lifespans(first, last, len(pts), n_steps)
    _check(max_dimension, epsilon)

    def run(track: Sequence[int], events: bool) -> dict[str, Any]:
        return _core.rips_zigzag(
            pts,
            starts,
            ends,
            steps,
            float(epsilon),
            max_dimension,
            max_bytes,
            list(track),
            events,
            callback,
            shortcuts,
        )

    return _barcode(run, steps, representatives, min_representative_lifetime)


def zigzag(
    simplices: Sequence[Sequence[int]],
    first: ArrayLike,
    last: ArrayLike,
    max_dimension: int = 1,
    *,
    n_steps: int | None = None,
    representatives: int | Sequence[int] = 0,
    min_representative_lifetime: int = 1,
    max_bytes: int = DEFAULT_MAX_BYTES,
    callback: Callback | None = None,
) -> Barcode:
    """Zigzag barcode of explicit simplices with lifespans.

    Simplex ``i`` is present on the steps ``first[i] .. last[i]``; its faces must be present
    whenever it is. A simplex may appear several times with disjoint lifespans. Simplices above
    ``max_dimension + 1`` are not accepted. Other arguments as in :func:`rips_zigzag`.
    """
    sizes = np.fromiter((len(s) for s in simplices), dtype=np.uint8, count=len(simplices))
    vertices = np.fromiter(
        (v for s in simplices for v in s), dtype=np.uint32, count=int(sizes.sum(dtype=np.int64))
    )
    starts, ends, steps = _lifespans(first, last, len(sizes), n_steps)
    _check(max_dimension, 0.0)

    def run(track: Sequence[int], events: bool) -> dict[str, Any]:
        return _core.filtration_zigzag(
            vertices,
            sizes,
            starts,
            ends,
            steps,
            max_dimension,
            max_bytes,
            list(track),
            events,
            callback,
        )

    return _barcode(run, steps, representatives, min_representative_lifetime)


def _lifespans(
    first: ArrayLike, last: ArrayLike, n: int, n_steps: int | None
) -> tuple[NDArray[np.int32], NDArray[np.int32], int]:
    starts = np.ascontiguousarray(first, dtype=np.int32)
    ends = np.ascontiguousarray(last, dtype=np.int32)
    if starts.shape != (n,) or ends.shape != (n,):
        raise ValueError("first and last need one entry per point or simplex")
    steps = int(ends.max()) + 1 if n_steps is None and n else int(n_steps or 1)
    if steps < 1 or steps > _core.MAX_STEPS:
        raise ValueError(f"n_steps must be between 1 and {_core.MAX_STEPS}")
    return starts, ends, steps


def _check(max_dimension: int, epsilon: float) -> None:
    if not 0 <= max_dimension <= MAX_DIMENSION:
        raise ValueError(f"max_dimension must be between 0 and {MAX_DIMENSION}")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be a finite non-negative number")


def _barcode(
    run: Callable[[Sequence[int], bool], dict[str, Any]],
    n_steps: int,
    representatives: int | Sequence[int],
    min_lifetime: int,
) -> Barcode:
    wanted = representatives if isinstance(representatives, int) else len(representatives) > 0
    raw = run((), bool(wanted))
    barcode = _bars(raw, n_steps)
    if not wanted:
        return barcode
    if isinstance(representatives, int):
        chosen = barcode.longest(representatives, min_lifetime=min_lifetime)
    else:
        chosen = sorted({int(i) for i in representatives})
        if chosen and not 0 <= chosen[0] <= chosen[-1] < len(barcode):
            raise IndexError("representative bar index out of range")
    if not chosen:
        return barcode
    ids = [int(barcode._ids[i]) for i in chosen]
    birth, death = raw["birth"], raw["death"]
    until, rewrites = plan(raw["events"], ids, birth)
    second = run(sorted(until), False)
    history = histories(until, death, second)
    rewrite(history, rewrites)
    out = {
        index: [_representative(segment) for segment in history[bar]]
        for index, bar in zip(chosen, ids, strict=True)
    }
    return Barcode(
        n_steps=barcode.n_steps,
        dimension=barcode.dimension,
        birth=barcode.birth,
        death=barcode.death,
        representatives=out,
        stats={**barcode.stats, "representative_pass": second["stats"]},
        _ids=barcode._ids,
    )


def _representative(segment: Segment) -> Representative:
    start, end, cycle = segment
    return Representative(start, end, tuple(sorted(cycle)))


def _bars(raw: dict[str, Any], n_steps: int) -> Barcode:
    dim, birth, death = raw["dim"], raw["birth"], raw["death"]
    ids = np.flatnonzero(birth < death)
    order = np.lexsort((ids, death[ids], birth[ids], dim[ids]))
    ids = ids[order]
    return Barcode(
        n_steps=n_steps,
        dimension=dim[ids].astype(np.int32),
        birth=birth[ids].astype(np.int32),
        death=death[ids].astype(np.int32),
        stats=dict(raw["stats"]),
        _ids=ids.astype(np.int64),
    )
