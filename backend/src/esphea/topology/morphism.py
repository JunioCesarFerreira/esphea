"""The morphism from the union zigzag to the zigzag of every candidate.

At every generation the union complex ``W_t = VR(P_{t-1} + P_t)`` is the subcomplex of
``C_t = VR(R_t)`` left when the offspring discarded at ``t`` are taken out, and both
zigzags share the complexes ``VR(P_t)``. The inclusions make the squares commute, so
they induce a morphism of zigzag modules

    phi: H(P_{t-1}) -> H(W_t) <- H(P_t)   ==>   H(P_{t-1}) -> H(C_t) <- H(P_t),

the identity on every ``P_t`` and ``phi_t: H(W_t) -> H(C_t)`` on every ``R_t``. It
separates what selection keeps from what the discarded offspring do:

* ``ker phi_t``: classes of the parents and the survivors that the discarded offspring
  fill or join (a hole they cover, two niches they bridge);
* ``coker phi_t``: classes that only exist with the discarded offspring (exploration that
  selection throws away);
* ``im phi``: the structure that both views share, followed across generations.

**One zigzag gives all of them.** Take the zigzag of complexes ``Z``

    ... VR(P_{t-1}) -> W_t -> C_t <- W_t <- VR(P_t) -> W_{t+1} -> ...

with steps ``4t - 3`` (``W_t``), ``4t - 2`` (``C_t``), ``4t - 1`` (``W_t`` again) and
``4t`` (``P_t``). It is the Rips zigzag of the same individuals with other lifespans
(``diamond_lifespans``), so zzrips computes it like any other. Both arrows into ``C_t``
are the same map ``phi_t``, so in a decomposition of ``H(Z)`` their images are spanned by
the same bars: a bar through ``C_t`` contains both copies of ``W_t``, or is the bar
``[C_t, C_t]``. Hence, with the steps of ``Z`` restricted to the even ones (``P_t`` and
``C_t``, the steps ``2t`` and ``2t - 1`` of the original zigzag):

* the bars of ``Z`` restricted are the barcode of ``H(P) -> H(C) <- H(P)``;
* without the bars ``[C_t, C_t]`` they are the barcode of ``im phi`` (a quotient of the
  union module, a submodule of the other);
* ``dim coker phi_t`` is the number of bars ``[C_t, C_t]`` and ``dim ker phi_t`` the
  number of bars that die entering ``C_t`` (as many are born leaving it).

The bars that die entering ``C_t`` also tell where the kernel comes from: a bar alive on
``P_{t-1}`` is a feature of the parents that the discarded offspring kill; one born on
``W_t`` is a class of the union only. Leaving ``C_t``, a bar that lives on into ``P_t`` is
a feature of the survivors that the discarded offspring would have killed.

The union zigzag itself is computed directly (it is not a restriction of ``Z``).
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

import zzrips
from esphea.core.types import BoolArray, IntArray
from esphea.topology.zigzag import (
    DEFAULT_MAX_BYTES,
    SimplexBudgetExceededError,
    ZigzagSequence,
    discarded_offspring,
)


class MorphismModule(StrEnum):
    """Zigzag modules of the morphism whose barcodes are kept."""

    UNION = "union"  # H(P_{t-1}) -> H(W_t) <- H(P_t)
    IMAGE = "image"  # im phi
    RIPS = "rips"  # H(P_{t-1}) -> H(C_t) <- H(P_t)


POINTWISE_FIELDS = (
    "betti_p",  # dim H(P_t)
    "betti_w",  # dim H(W_t)
    "betti_c",  # dim H(C_t)
    "rank",  # rank phi_t
    "kernel",  # dim ker phi_t
    "kernel_parents",  # of which features of P_{t-1}
    "kernel_survivors",  # classes of the kernel that live on in P_t
    "cokernel",  # dim coker phi_t
)
"""Per generation and dimension; at generation 0 only ``betti_p`` is defined (0 elsewhere)."""


def diamond_lifespans(first: IntArray, last: IntArray) -> tuple[IntArray, IntArray]:
    """Lifespans in the zigzag ``Z`` of the lifespans ``first .. last`` of the original one.

    A step ``2t`` (``P_t``) becomes ``4t``; an offspring created at ``R_t`` arrives on the
    first copy of ``W_t`` (``4t - 3``) and a parent discarded at ``R_t`` leaves after the
    second (``4t - 1``), except an offspring discarded at once, present on ``C_t`` only
    (``4t - 2``).
    """
    discarded = discarded_offspring(first, last)
    first_z = np.where(first % 2 == 1, 2 * first - 1, 2 * first)
    last_z = np.where(last % 2 == 1, 2 * last + 1, 2 * last)
    first_z = np.where(discarded, 2 * first, first_z)
    last_z = np.where(discarded, 2 * last, last_z)
    return first_z.astype(np.intp), last_z.astype(np.intp)


def restrict_to_original(birth: IntArray, death: IntArray) -> tuple[IntArray, IntArray, BoolArray]:
    """Bars of ``Z`` restricted to its even steps, in steps of the original zigzag.

    Returns the births, the deaths and the mask of the bars that meet an even step.
    """
    first = (birth + 1) // 2
    last = (death - 1) // 2
    return first, last + 1, first <= last


@dataclass(frozen=True, slots=True)
class ModuleBars:
    """Bars ``[birth, death)`` in steps of the original zigzag."""

    dimension: IntArray
    birth: IntArray
    death: IntArray


@dataclass(slots=True)
class MorphismResult:
    epsilon: float
    n_generations: int
    max_dimension: int
    bars: dict[MorphismModule, ModuleBars] = field(default_factory=dict)
    diamond: ModuleBars | None = None  # bars of Z, in its own steps
    # field -> array (dimension, generation)
    pointwise: dict[str, IntArray] = field(default_factory=dict)
    n_simplices: dict[str, int] = field(default_factory=dict)

    @property
    def n_steps(self) -> int:
        return 2 * self.n_generations + 1


def _module(barcode: zzrips.Barcode) -> ModuleBars:
    return ModuleBars(
        dimension=barcode.dimension.astype(np.intp),
        birth=barcode.birth.astype(np.intp),
        death=barcode.death.astype(np.intp),
    )


def pointwise_counts(
    diamond: ModuleBars, n_generations: int, max_dimension: int
) -> dict[str, IntArray]:
    """The fields of ``POINTWISE_FIELDS`` from the bars of ``Z``."""
    shape = (max_dimension + 1, n_generations + 1)
    counts = {name: np.zeros(shape, dtype=np.intp) for name in POINTWISE_FIELDS}
    n_steps = 4 * n_generations + 1
    dims, birth, death = diamond.dimension, diamond.birth, diamond.death
    for d in range(max_dimension + 1):
        mine = dims == d
        b, e = birth[mine], death[mine]
        cover = np.zeros(n_steps + 1, dtype=np.intp)  # bars alive on every step of Z
        np.add.at(cover, b, 1)
        np.add.at(cover, e, -1)
        cover = np.cumsum(cover)[:n_steps]
        t = np.arange(1, n_generations + 1)
        counts["betti_p"][d] = cover[4 * np.arange(n_generations + 1)]
        counts["betti_w"][d, 1:] = cover[4 * t - 3]
        counts["betti_c"][d, 1:] = cover[4 * t - 2]
        dies = (e % 4 == 2) & (e < n_steps)  # last alive on a W_t before C_t
        generation = (e + 2) // 4
        np.add.at(counts["kernel"][d], generation[dies], 1)
        np.add.at(counts["kernel_parents"][d], generation[dies & (b <= e - 2)], 1)
        born = b % 4 == 3  # born on the W_t after C_t
        survives = born & (e > b + 1)
        np.add.at(counts["kernel_survivors"][d], (b[survives] + 1) // 4, 1)
        lone = (b % 4 == 2) & (e == b + 1)
        np.add.at(counts["cokernel"][d], (b[lone] + 2) // 4, 1)
    counts["rank"] = counts["betti_w"] - counts["kernel"]
    counts["rank"][:, 0] = 0
    return counts


def compute_morphism(
    sequence: ZigzagSequence,
    epsilon: float,
    max_dimension: int,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    should_stop: Callable[[], bool] = lambda: False,
    on_zigzag: Callable[[], None] = lambda: None,
) -> MorphismResult:
    """Barcodes of the union zigzag, of ``im phi`` and of the zigzag of every candidate, and
    the ranks of ``phi`` at every generation, for ``H_0 .. H_max_dimension`` at ``epsilon``.

    ``on_zigzag`` is called after each of the two zigzags (for progress).
    """
    n_steps = sequence.n_steps

    def stop(step: int, total: int) -> bool:
        return should_stop()

    def run(
        points: np.ndarray, first: IntArray, last: IntArray, steps: int, name: str
    ) -> zzrips.Barcode:
        try:
            return zzrips.rips_zigzag(
                points,
                first,
                last,
                epsilon,
                max_dimension,
                n_steps=steps,
                max_bytes=max_bytes,
                callback=stop,
            )
        except InterruptedError as error:
            raise InterruptedError("the morphism analysis was asked to stop") from error
        except zzrips.MemoryBudgetExceededError as error:
            raise SimplexBudgetExceededError(f"{error} ({name}, epsilon {epsilon:g})") from error

    first_z, last_z = diamond_lifespans(sequence.first, sequence.last)
    diamond = run(sequence.points, first_z, last_z, 2 * n_steps - 1, "candidates")
    on_zigzag()
    keep = ~discarded_offspring(sequence.first, sequence.last)
    union = run(sequence.points[keep], sequence.first[keep], sequence.last[keep], n_steps, "union")
    on_zigzag()

    z = _module(diamond)
    birth, death, meets = restrict_to_original(z.birth, z.death)
    lone = (z.birth % 4 == 2) & (z.death == z.birth + 1)  # [C_t, C_t]: the cokernel
    result = MorphismResult(
        epsilon=epsilon,
        n_generations=sequence.n_generations,
        max_dimension=max_dimension,
        diamond=z,
    )
    result.bars[MorphismModule.UNION] = _module(union)
    result.bars[MorphismModule.RIPS] = ModuleBars(z.dimension[meets], birth[meets], death[meets])
    image = meets & ~lone
    result.bars[MorphismModule.IMAGE] = ModuleBars(z.dimension[image], birth[image], death[image])
    result.pointwise = pointwise_counts(z, sequence.n_generations, max_dimension)
    for name, barcode in (("candidates", diamond), ("union", union)):
        stats = barcode.stats
        result.n_simplices[name] = int(stats["simplices"] + stats["certified"] + stats["forgotten"])
    return result


@dataclass(frozen=True, slots=True)
class ModuleSummary:
    """Bars of one module; lifetimes in steps of the original zigzag."""

    n_bars: int
    n_long: int  # alive on at least ``long_lifetime`` steps
    mean_lifetime: float | None
    max_lifetime: int


@dataclass(frozen=True, slots=True)
class MorphismSummary:
    """Scalar description of a run's morphism at one scale and dimension.

    Shares are over the generations ``1 .. T`` (``None`` when the denominator is zero):
    ``kernel_share`` is the part of ``H(W_t)`` that the discarded offspring kill,
    ``cokernel_share`` the part of ``H(C_t)`` that only exists with them, and
    ``kernel_parents_share`` the part of the kernel made of features of the parents.
    """

    long_lifetime: int
    modules: dict[MorphismModule, ModuleSummary]
    kernel_share: float | None
    cokernel_share: float | None
    kernel_parents_share: float | None
    mean_kernel: float
    mean_cokernel: float
    mean_rank: float


def _share(part: float, whole: float) -> float | None:
    return part / whole if whole > 0 else None


def summarize_morphism(
    bars: dict[MorphismModule, IntArray], pointwise: dict[str, IntArray], long_lifetime: int
) -> MorphismSummary:
    """``bars``: rows ``(birth, death)`` per module; ``pointwise``: fields per generation."""
    modules = {}
    for module, rows in bars.items():
        lifetimes = rows[:, 1] - rows[:, 0] if len(rows) else np.zeros(0, dtype=np.intp)
        modules[module] = ModuleSummary(
            n_bars=len(lifetimes),
            n_long=int(np.count_nonzero(lifetimes >= long_lifetime)),
            mean_lifetime=float(lifetimes.mean()) if len(lifetimes) else None,
            max_lifetime=int(lifetimes.max()) if len(lifetimes) else 0,
        )
    total = {name: float(values[1:].sum()) for name, values in pointwise.items()}
    n_generations = max(len(pointwise["kernel"]) - 1, 1)
    return MorphismSummary(
        long_lifetime=long_lifetime,
        modules=modules,
        kernel_share=_share(total["kernel"], total["betti_w"]),
        cokernel_share=_share(total["cokernel"], total["betti_c"]),
        kernel_parents_share=_share(total["kernel_parents"], total["kernel"]),
        mean_kernel=total["kernel"] / n_generations,
        mean_cokernel=total["cokernel"] / n_generations,
        mean_rank=total["rank"] / n_generations,
    )
