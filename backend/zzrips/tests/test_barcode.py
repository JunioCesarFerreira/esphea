"""Barcodes: agreement with Dionysus, internal consistency and input validation."""

import threading
from collections import Counter

import numpy as np
import pytest

import zzrips
from helpers import as_counter, dionysus_bars, evolutionary_lifespans, rips_simplices
from zzrips import _core


def _case(seed: int, n_max: int = 30, dim: int | None = None):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, n_max))
    first, last, n_steps = evolutionary_lifespans(rng, n, int(rng.integers(1, 6)))
    points = rng.random((n, int(rng.integers(1, 4))))
    max_dim = int(rng.integers(0, 3)) if dim is None else dim
    epsilon = float(rng.uniform(0.1, 0.5))
    return points, first, last, n_steps, epsilon, max_dim


@pytest.mark.parametrize("seed", range(150))
def test_agrees_with_dionysus(seed: int) -> None:
    pytest.importorskip("dionysus")
    points, first, last, n_steps, epsilon, max_dim = _case(seed)
    simplices = rips_simplices(points, first, last, epsilon, max_dim + 1)
    want = dionysus_bars(simplices, n_steps, max_dim)
    rips = zzrips.rips_zigzag(points, first, last, epsilon, max_dim, n_steps=n_steps)
    plain = zzrips.rips_zigzag(
        points, first, last, epsilon, max_dim, n_steps=n_steps, shortcuts=False
    )
    explicit = zzrips.zigzag(
        [s for s, _, _ in simplices],
        [a for _, a, _ in simplices],
        [b for _, _, b in simplices],
        max_dim,
        n_steps=n_steps,
    )
    assert as_counter(rips) == want
    assert as_counter(plain) == want
    assert as_counter(explicit) == want


@pytest.mark.parametrize("seed", range(12))
def test_larger_clouds_agree_with_dionysus(seed: int) -> None:
    pytest.importorskip("dionysus")
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(40, 90))
    first, last, n_steps = evolutionary_lifespans(rng, n, int(rng.integers(3, 8)))
    points = rng.random((n, 2 + seed % 3))
    max_dim = seed % 3
    epsilon = float(rng.uniform(0.15, 0.3))
    simplices = rips_simplices(points, first, last, epsilon, max_dim + 1)
    want = dionysus_bars(simplices, n_steps, max_dim)
    got = zzrips.rips_zigzag(points, first, last, epsilon, max_dim, n_steps=n_steps)
    assert as_counter(got) == want


@pytest.mark.parametrize("seed", range(40))
def test_rebuilding_the_boundaries_at_every_step_changes_nothing(seed: int) -> None:
    pytest.importorskip("dionysus")
    points, first, last, n_steps, epsilon, max_dim = _case(2000 + seed)
    simplices = rips_simplices(points, first, last, epsilon, max_dim + 1)
    want = dionysus_bars(simplices, n_steps, max_dim)
    for shortcuts in (True, False):
        raw = _core.rips_zigzag(
            np.ascontiguousarray(points, dtype=np.float64),
            first.astype(np.int32),
            last.astype(np.int32),
            n_steps,
            epsilon,
            max_dim,
            1 << 30,
            [],
            False,
            None,
            shortcuts,
            rebuild_ratio=0,
        )
        assert raw["stats"]["rebuilds"] == n_steps
        got = Counter(
            zip(raw["dim"].tolist(), raw["birth"].tolist(), raw["death"].tolist(), strict=True)
        )
        assert got == want


def test_rebuilds_are_rare_when_the_reductions_stay_cheap() -> None:
    rng = np.random.default_rng(8)
    first, last, n_steps = evolutionary_lifespans(rng, 200, 20)
    barcode = zzrips.rips_zigzag(rng.random((200, 2)), first, last, 0.1, 1, n_steps=n_steps)
    assert barcode.stats["rebuilds"] < n_steps // 2


def test_shortcuts_are_taken_and_change_nothing() -> None:
    rng = np.random.default_rng(7)
    first, last, n_steps = evolutionary_lifespans(rng, 300, 12)
    points = rng.random((300, 3))
    fast = zzrips.rips_zigzag(points, first, last, 0.25, 1, n_steps=n_steps)
    plain = zzrips.rips_zigzag(points, first, last, 0.25, 1, n_steps=n_steps, shortcuts=False)
    assert as_counter(fast) == as_counter(plain)
    assert fast.stats["certified"] > 0
    assert fast.stats["pairs"] > 0
    assert fast.stats["simplices"] < plain.stats["simplices"]


def test_only_bars_alive_on_some_step_are_kept() -> None:
    """Dense Rips zigzags create and kill many classes within one transition; the engine keeps
    none of them (they once outnumbered the bars by orders of magnitude and filled the memory)."""
    rng = np.random.default_rng(4)
    first, last, n_steps = evolutionary_lifespans(rng, 300, 10)
    points = rng.random((300, 3))
    raw = _core.rips_zigzag(
        points,
        first.astype(np.int32),
        last.astype(np.int32),
        n_steps,
        0.3,
        2,
        1 << 30,
        [],
        True,
        None,
    )
    assert len(raw["birth"]) > 0
    assert np.all(raw["birth"] < raw["death"])
    events = raw["events"].reshape(-1, 3)
    bars = len(raw["birth"])
    assert np.all((events[:, 1:] >= 0) & (events[:, 1:] < bars))
    # an event only involves bars born before it
    assert np.all(raw["birth"][events[:, 1]] < events[:, 0])
    assert np.all(raw["birth"][events[:, 2]] < events[:, 0])
    barcode = zzrips.rips_zigzag(points, first, last, 0.3, 2, n_steps=n_steps)
    assert len(barcode) == bars


def test_repeated_simplices() -> None:
    """A loop that disappears and comes back is two bars; a vertex can leave and come back."""
    loop = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 2)]
    simplices = [*loop, (0, 1, 2), (0, 1, 2)]
    first = [0, 0, 0, 0, 0, 0, 1, 3]
    last = [4, 4, 4, 4, 4, 4, 1, 3]
    got = as_counter(zzrips.zigzag(simplices, first, last, 1))
    assert got[(1, 0, 1)] == 1
    assert got[(1, 2, 3)] == 1
    assert got[(1, 4, 5)] == 1
    assert got[(0, 0, 5)] == 1
    vertex = as_counter(zzrips.zigzag([(0,), (0,)], [0, 2], [0, 3], 0))
    assert vertex == {(0, 0, 1): 1, (0, 2, 4): 1}


def test_empty_and_degenerate_inputs() -> None:
    empty = zzrips.rips_zigzag(np.zeros((0, 2)), [], [], 1.0, 1, n_steps=3)
    assert len(empty) == 0
    # coincident points at scale zero form one component
    same = zzrips.rips_zigzag(np.zeros((4, 3)), [0] * 4, [2] * 4, 0.0, 2)
    assert as_counter(same) == {(0, 0, 3): 1}
    # far points never connect
    far = zzrips.rips_zigzag(np.eye(5) * 10, [0] * 5, [0] * 5, 1.0, 1)
    assert as_counter(far) == {(0, 0, 1): 5}


def test_high_dimensional_points() -> None:
    pytest.importorskip("dionysus")
    rng = np.random.default_rng(3)
    first, last, n_steps = evolutionary_lifespans(rng, 40, 4)
    points = rng.random((40, 10))
    eps = 0.9
    want = dionysus_bars(rips_simplices(points, first, last, eps, 2), n_steps, 1)
    assert as_counter(zzrips.rips_zigzag(points, first, last, eps, 1, n_steps=n_steps)) == want


@pytest.mark.parametrize(
    ("simplices", "first", "last", "message"),
    [
        ([(0, 1)], [0], [0], "before its faces"),
        ([(0,), (1,), (0, 1)], [0, 0, 0], [0, 0, 1], "invalid|lifespan|steps|leaves"),
        ([(0,), (0,)], [0, 0], [1, 1], "present"),
        ([(0, 0)], [0], [0], "repeated"),
    ],
)
def test_invalid_zigzags(simplices, first, last, message) -> None:
    with pytest.raises(ValueError, match=message):
        zzrips.zigzag(simplices, first, last, 1, n_steps=2)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="max_dimension"):
        zzrips.rips_zigzag(np.zeros((2, 2)), [0, 0], [0, 0], 1.0, zzrips.MAX_DIMENSION + 1)
    with pytest.raises(ValueError, match="epsilon"):
        zzrips.rips_zigzag(np.zeros((2, 2)), [0, 0], [0, 0], float("nan"), 1)
    with pytest.raises(ValueError, match="first"):
        zzrips.rips_zigzag(np.zeros((2, 2)), [0], [0, 0], 1.0, 1)
    with pytest.raises(ValueError, match="first <= last"):
        zzrips.rips_zigzag(np.zeros((2, 2)), [1, 0], [0, 0], 1.0, 1)
    with pytest.raises(ValueError, match="finite"):
        zzrips.rips_zigzag(np.array([[0.0, np.inf]]), [0], [0], 1.0, 1)


def test_memory_budget() -> None:
    rng = np.random.default_rng(1)
    points = rng.random((200, 2))
    with pytest.raises(zzrips.MemoryBudgetExceededError, match="MiB"):
        zzrips.rips_zigzag(points, [0] * 200, [0] * 200, 0.5, 1, max_bytes=1 << 16)
    assert issubclass(zzrips.MemoryBudgetExceededError, MemoryError)


def test_callback_reports_progress_and_stops() -> None:
    rng = np.random.default_rng(2)
    first, last, n_steps = evolutionary_lifespans(rng, 50, 5)
    seen: list[tuple[int, int]] = []
    zzrips.rips_zigzag(
        rng.random((50, 2)),
        first,
        last,
        0.2,
        1,
        n_steps=n_steps,
        callback=lambda s, n: seen.append((s, n)),
    )
    assert seen == [(s, n_steps) for s in range(n_steps)]
    with pytest.raises(InterruptedError):
        zzrips.rips_zigzag(
            rng.random((50, 2)),
            first,
            last,
            0.2,
            1,
            n_steps=n_steps,
            callback=lambda s, n: s == 3,
        )

    def boom(step: int, n: int) -> None:
        raise KeyError("from the callback")

    with pytest.raises(KeyError, match="from the callback"):
        zzrips.rips_zigzag(rng.random((50, 2)), first, last, 0.2, 1, callback=boom)


def test_threads_run_concurrently_with_the_same_result() -> None:
    rng = np.random.default_rng(5)
    first, last, n_steps = evolutionary_lifespans(rng, 400, 10)
    points = rng.random((400, 3))
    reference = as_counter(zzrips.rips_zigzag(points, first, last, 0.2, 1, n_steps=n_steps))
    results: list[object] = [None] * 4

    def work(i: int) -> None:
        results[i] = as_counter(zzrips.rips_zigzag(points, first, last, 0.2, 1, n_steps=n_steps))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(r == reference for r in results)


def test_a_long_step_checks_the_budget_and_polls_while_it_runs() -> None:
    rng = np.random.default_rng(11)
    n = 1500
    points = rng.random((n, 3))
    first = np.r_[np.zeros(n // 2), np.ones(n - n // 2)].astype(np.int32)
    last = np.full(n, 1, np.int32)
    with pytest.raises(zzrips.MemoryBudgetExceededError):
        zzrips.rips_zigzag(points, first, last, 0.6, 1, max_bytes=8 << 20)
    polls: list[int] = []
    with pytest.raises(InterruptedError):
        zzrips.rips_zigzag(
            points, first, last, 0.6, 1, callback=lambda s, n: polls.append(s) or len(polls) > 1
        )
    assert polls[:2] == [0, 0]  # the second call came from inside step 1
