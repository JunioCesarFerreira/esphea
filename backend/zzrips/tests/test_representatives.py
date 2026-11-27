"""Representatives are zigzag representatives, checked by linear algebra over Z/2."""

from functools import partial

import numpy as np
import pytest

import zzrips
from helpers import check_representative, evolutionary_lifespans, rips_simplices
from zzrips import _core


@pytest.mark.parametrize("seed", range(60))
def test_every_bar_gets_a_valid_representative(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 28))
    first, last, n_steps = evolutionary_lifespans(rng, n, int(rng.integers(1, 6)))
    points = rng.random((n, 2))
    max_dim = 1 + seed % 2
    epsilon = float(rng.uniform(0.2, 0.5))
    simplices = rips_simplices(points, first, last, epsilon, max_dim + 1)
    barcode = zzrips.rips_zigzag(
        points,
        first,
        last,
        epsilon,
        max_dim,
        n_steps=n_steps,
        representatives=range(0),  # barcode first, then every bar explicitly
    )
    every = list(range(len(barcode)))
    if not every:
        return
    full = zzrips.rips_zigzag(
        points, first, last, epsilon, max_dim, n_steps=n_steps, representatives=every
    )
    assert sorted(full.representatives) == every
    for i in every:
        check_representative(
            simplices,
            n_steps,
            int(full.dimension[i]),
            int(full.birth[i]),
            int(full.death[i]),
            full.representatives[i],
        )


@pytest.mark.parametrize("seed", range(30))
def test_representatives_stay_valid_when_the_boundaries_are_rebuilt(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_core, "rips_zigzag", partial(_core.rips_zigzag, rebuild_ratio=0))
    rng = np.random.default_rng(700 + seed)
    n = int(rng.integers(8, 30))
    first, last, n_steps = evolutionary_lifespans(rng, n, int(rng.integers(2, 7)))
    points = rng.random((n, 2 + seed % 2))
    max_dim = 1 + seed % 2
    epsilon = float(rng.uniform(0.25, 0.5))
    simplices = rips_simplices(points, first, last, epsilon, max_dim + 1)
    barcode = zzrips.rips_zigzag(points, first, last, epsilon, max_dim, n_steps=n_steps)
    every = list(range(len(barcode)))
    full = zzrips.rips_zigzag(
        points, first, last, epsilon, max_dim, n_steps=n_steps, representatives=every
    )
    assert full.stats["rebuilds"] == n_steps
    for i in every:
        check_representative(
            simplices,
            n_steps,
            int(full.dimension[i]),
            int(full.birth[i]),
            int(full.death[i]),
            full.representatives[i],
        )


@pytest.mark.parametrize("seed", range(20))
def test_tracking_a_few_bars_gives_valid_representatives(seed: int) -> None:
    rng = np.random.default_rng(500 + seed)
    first, last, n_steps = evolutionary_lifespans(rng, 30, 6)
    points = rng.random((30, 2))
    simplices = rips_simplices(points, first, last, 0.3, 2)
    barcode = zzrips.rips_zigzag(points, first, last, 0.3, 1, n_steps=n_steps, representatives=2)
    assert barcode.representatives
    for i, segments in barcode.representatives.items():
        check_representative(
            simplices,
            n_steps,
            int(barcode.dimension[i]),
            int(barcode.birth[i]),
            int(barcode.death[i]),
            segments,
        )


def test_longest_selection() -> None:
    rng = np.random.default_rng(9)
    first, last, n_steps = evolutionary_lifespans(rng, 60, 8)
    barcode = zzrips.rips_zigzag(
        rng.random((60, 2)),
        first,
        last,
        0.2,
        1,
        n_steps=n_steps,
        representatives=3,
        min_representative_lifetime=2,
    )
    for dim in (0, 1):
        chosen = [i for i in barcode.representatives if barcode.dimension[i] == dim]
        lifetimes = barcode.lifetime[barcode.dimension == dim]
        assert len(chosen) == min(3, int((lifetimes >= 2).sum()))
        if chosen:
            assert min(barcode.lifetime[chosen]) == sorted(lifetimes[lifetimes >= 2])[-len(chosen)]


def test_explicit_zigzag_representatives() -> None:
    loop = [(0,), (1,), (2,), (3,), (0, 1), (1, 2), (2, 3), (0, 3)]
    simplices = [*loop, (0, 2), (0, 1, 2), (0, 2, 3)]
    first = [0] * 8 + [1, 1, 3]
    last = [4] * 8 + [3, 1, 3]
    barcode = zzrips.zigzag(simplices, first, last, 1, representatives=10)
    spans = [(s, a, b) for s, a, b in zip(simplices, first, last, strict=True)]
    for i, segments in barcode.representatives.items():
        check_representative(
            spans,
            5,
            int(barcode.dimension[i]),
            int(barcode.birth[i]),
            int(barcode.death[i]),
            segments,
        )


@pytest.mark.parametrize("seed", range(6))
def test_few_tracked_bars_among_many_basis_changes(seed: int) -> None:
    """Regression: a rewrite whose giver is only needed up to an earlier step must not be
    applied beyond it (tracking few bars among many, so that needs are partial)."""
    rng = np.random.default_rng(900 + seed)
    first, last, n_steps = evolutionary_lifespans(rng, 220, 14)
    points = rng.random((220, 3))
    epsilon = 0.28
    simplices = rips_simplices(points, first, last, epsilon, 2)
    barcode = zzrips.rips_zigzag(
        points, first, last, epsilon, 1, n_steps=n_steps, representatives=1
    )
    assert barcode.stats["column_additions"] > 0
    for i, segments in barcode.representatives.items():
        check_representative(
            simplices,
            n_steps,
            int(barcode.dimension[i]),
            int(barcode.birth[i]),
            int(barcode.death[i]),
            segments,
        )


def test_rewrite_plan_keeps_only_the_needed_rewrites() -> None:
    """Bar 0 is tracked and receives bar 1 at step 5; bar 1 receives bar 2 later, at step 8.
    Bar 0 takes bar 1 as it was at step 5, so the later rewrite (and bar 2) is not needed,
    although bar 1 is needed on steps that the later rewrite covers."""
    from zzrips._representatives import plan  # noqa: PLC0415

    events = np.array([5, 0, 1, 8, 1, 2], dtype=np.int32)
    until, rewrites = plan(events, [0], np.zeros(3, dtype=np.int32))
    assert rewrites == [(0, 1, 0, 4)]
    assert until[1] == 4
    assert 2 not in until
