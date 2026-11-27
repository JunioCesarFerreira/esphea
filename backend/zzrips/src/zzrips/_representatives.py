"""Zigzag representatives of bars from the cycles of the engine's basis.

The engine keeps a basis of every homology group compatible with the right filtration. The cycle of
a bar is a valid representative step by step, except that a change of basis can add the cycle of a
bar of lower order to it, which changes its class. A representative must instead be a sequence of
cycles, one per step of the bar, in which consecutive cycles are homologous in the larger complex.
Such a sequence is obtained by rewriting the history of the receiver: when, at step ``k``, the cycle
of bar ``r`` receives the cycle of bar ``g``, the earlier cycles of ``r`` (on the steps where both
bars are alive) receive the earlier cycles of ``g``. On a step where ``g`` was born by a removal,
the junction stays homologous because ``g`` vanishes on the larger complex. A bar that dies by an
insertion takes the cycles of the other bars of the class that dies in the same way.
"""

from bisect import bisect_right
from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

Simplex = tuple[int, ...]
Cycle = frozenset[Simplex]
Segment = tuple[int, int, Cycle]  # steps start..end (inclusive)


def needed_bars(
    events: NDArray[np.int32], tracked: Iterable[int], birth: NDArray[np.int32]
) -> dict[int, int]:
    """Bars whose cycles are needed, with the last step at which they are.

    Walks the events backwards: an event at step ``k`` rewrites the receiver on the steps
    ``max(births)..k - 1``; where the receiver is needed there, so is the giver (as it was at
    ``k``, which only depends on earlier events).
    """
    until = {int(b): np.iinfo(np.int32).max for b in tracked}
    for k, receiver, giver in events.reshape(-1, 3)[::-1].tolist():
        need = until.get(receiver, -1)
        lo = max(int(birth[receiver]), int(birth[giver]))
        if need >= lo:
            until[giver] = max(until.get(giver, -1), min(k - 1, need))
    return until


def histories(
    bars: Iterable[int],
    death: NDArray[np.int32],
    snapshot_bar: NDArray[np.uint32],
    snapshot_step: NDArray[np.int32],
    snapshot_size: NDArray[np.uint32],
    snapshot_dim: NDArray[np.int8],
    snapshot_vertices: NDArray[np.uint32],
) -> dict[int, list[Segment]]:
    """Piecewise-constant cycles of the given bars, from the snapshots of the engine."""
    wanted = set(bars)
    out: dict[int, list[Segment]] = {b: [] for b in wanted}
    offset = 0
    vertices = snapshot_vertices.tolist()
    for bar, step, size, dim in zip(
        snapshot_bar.tolist(),
        snapshot_step.tolist(),
        snapshot_size.tolist(),
        snapshot_dim.tolist(),
        strict=True,
    ):
        width = dim + 1
        if bar in wanted:
            cycle = frozenset(
                tuple(vertices[offset + i * width : offset + (i + 1) * width]) for i in range(size)
            )
            out[bar].append((step, step, cycle))
        offset += size * width
    for bar, segments in out.items():
        closed = []
        for i, (start, _, cycle) in enumerate(segments):
            end = segments[i + 1][0] - 1 if i + 1 < len(segments) else int(death[bar]) - 1
            closed.append((start, end, cycle))
        out[bar] = closed
    return out


def _at(segments: Sequence[Segment], step: int) -> Cycle:
    i = bisect_right([s for s, _, _ in segments], step) - 1
    if i < 0 or segments[i][1] < step:
        return frozenset()
    return segments[i][2]


def _merge(segments: list[Segment]) -> list[Segment]:
    merged: list[Segment] = []
    for start, end, cycle in segments:
        if merged and merged[-1][2] == cycle and merged[-1][1] == start - 1:
            merged[-1] = (merged[-1][0], end, cycle)
        else:
            merged.append((start, end, cycle))
    return merged


def _add_range(target: list[Segment], giver: list[Segment], lo: int, hi: int) -> list[Segment]:
    """target(t) += giver(t) for t in lo..hi."""
    cuts = {lo, hi + 1}
    for segments in (target, giver):
        for start, end, _ in segments:
            if lo < start <= hi:
                cuts.add(start)
            if lo <= end < hi:
                cuts.add(end + 1)
    points = sorted(cuts)
    out: list[Segment] = []
    for start, end, cycle in target:
        if end < lo or start > hi:
            out.append((start, end, cycle))
            continue
        if start < lo:
            out.append((start, lo - 1, cycle))
        for a, b in zip(points, points[1:], strict=False):
            a, b = max(a, start), min(b - 1, end)
            if a <= b:
                out.append((a, b, cycle ^ _at(giver, a)))
        if end > hi:
            out.append((hi + 1, end, cycle))
    return _merge(out)


def rewrite(
    history: dict[int, list[Segment]],
    events: NDArray[np.int32],
    until: dict[int, int],
    birth: NDArray[np.int32],
) -> None:
    """Applies the events, in order, to the histories of the bars that need them."""
    for k, receiver, giver in events.reshape(-1, 3).tolist():
        lo = max(int(birth[receiver]), int(birth[giver]))
        hi = min(k - 1, until.get(receiver, -1))
        if lo <= hi:
            history[receiver] = _add_range(history[receiver], history[giver], lo, hi)
