from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from ripser import ripser
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import zzrips
from esphea.topology.config import MORPHISM_ANALYSIS, MorphismAnalysisConfig, parse_analysis_config
from esphea.topology.morphism import (
    POINTWISE_FIELDS,
    ModuleBars,
    MorphismModule,
    compute_morphism,
    diamond_lifespans,
    summarize_morphism,
)
from esphea.topology.morphism_storage import MorphismResultReader, MorphismResultWriter
from esphea.topology.zigzag import MiddleComplex, ZigzagSequence, compute_zigzag


def random_sequence(rng: np.random.Generator, generations: int = 6, n: int = 14) -> ZigzagSequence:
    """A toy evolutionary process in the plane with random survival."""
    points = list(rng.random((n, 2)))
    first = [0] * n
    last = [0] * n
    population = list(range(n))
    for t in range(1, generations + 1):
        parents = np.array(points)[rng.choice(population, n)]
        children = list(range(len(points), len(points) + n))
        points.extend(parents + rng.normal(scale=0.15, size=(n, 2)))
        first.extend([2 * t - 1] * n)
        last.extend([2 * t - 1] * n)
        candidates = population + children
        population = [int(i) for i in rng.choice(candidates, n, replace=False)]
        for i in candidates:
            last[i] = 2 * t if i in population else 2 * t - 1
    return ZigzagSequence(np.array(points), np.array(first), np.array(last), generations)


def bar_counter(result_bars: ModuleBars, dimension: int) -> Counter[tuple[int, int]]:
    mine = result_bars.dimension == dimension
    return Counter(
        zip(result_bars.birth[mine].tolist(), result_bars.death[mine].tolist(), strict=True)
    )


def zigzag_counter(
    sequence: ZigzagSequence, epsilon: float, top: int, middle: MiddleComplex
) -> dict[int, Counter[tuple[int, int]]]:
    bars = compute_zigzag(sequence, epsilon, top, middle=middle).bars
    return {
        d: Counter((b.birth, b.death) for b in bars if b.dimension == d) for d in range(top + 1)
    }


def betti(points: np.ndarray, epsilon: float, dimension: int) -> int:
    if len(points) == 0:
        return 0
    bars = ripser(points, maxdim=dimension, thresh=epsilon)["dgms"][dimension]
    return int(np.sum((bars[:, 0] <= epsilon) & (bars[:, 1] > epsilon)))


def components(points: np.ndarray, epsilon: float) -> np.ndarray:
    n = len(points)
    pairs = cKDTree(points).query_pairs(epsilon, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    labels: np.ndarray = connected_components(graph, directed=False)[1]
    return labels


@pytest.mark.parametrize("seed", range(10))
def test_the_two_zigzags_are_the_union_and_the_rips_zigzags(seed: int) -> None:
    sequence = random_sequence(np.random.default_rng(seed))
    result = compute_morphism(sequence, 0.3, 1)
    for middle, module in (
        (MiddleComplex.RIPS, MorphismModule.RIPS),
        (MiddleComplex.UNION, MorphismModule.UNION),
    ):
        want = zigzag_counter(sequence, 0.3, 1, middle)
        for d in (0, 1):
            assert bar_counter(result.bars[module], d) == want[d]


@pytest.mark.parametrize("seed", range(10))
def test_pointwise_dimensions_are_those_of_the_complexes_and_of_the_map(seed: int) -> None:
    sequence = random_sequence(np.random.default_rng(100 + seed))
    epsilon = 0.3
    result = compute_morphism(sequence, epsilon, 1)
    points, first, last = sequence.points, sequence.first, sequence.last
    for t in range(1, sequence.n_generations + 1):
        r = 2 * t - 1
        candidates = np.flatnonzero((first <= r) & (last >= r))
        union = sequence.vertices(r, MiddleComplex.UNION)
        survivors = sequence.members(2 * t)
        for d in (0, 1):
            row = {name: int(result.pointwise[name][d, t]) for name in POINTWISE_FIELDS}
            assert row["betti_p"] == betti(points[survivors], epsilon, d)
            assert row["betti_w"] == betti(points[union], epsilon, d)
            assert row["betti_c"] == betti(points[candidates], epsilon, d)
            assert row["rank"] + row["kernel"] == row["betti_w"]
            assert row["rank"] + row["cokernel"] == row["betti_c"]
            assert row["kernel_parents"] <= row["kernel"]
            assert row["kernel_survivors"] <= row["kernel"]
        # H0 by brute force: phi_0 maps a component of W_t to the component of C_t holding it
        label = components(points[candidates], epsilon)
        in_union = np.isin(candidates, union)
        assert result.pointwise["rank"][0, t] == len(np.unique(label[in_union]))
        # and against the filtration W_t <= C_t for every dimension
        discarded = ~in_union
        filtration = zzrips.rips_zigzag(
            points[candidates],
            discarded.astype(np.int32),
            np.ones(len(candidates), np.int32),
            epsilon,
            1,
            n_steps=2,
        )
        for d in (0, 1):
            mine = filtration.dimension == d
            b, e = filtration.birth[mine], filtration.death[mine]
            assert result.pointwise["kernel"][d, t] == np.count_nonzero((b == 0) & (e == 1))
            assert result.pointwise["cokernel"][d, t] == np.count_nonzero(b == 1)


@pytest.mark.parametrize("seed", range(10))
def test_bars_through_the_candidates_hold_both_copies_of_the_union(seed: int) -> None:
    """The fact the image barcode rests on: both arrows into C_t are the same map."""
    sequence = random_sequence(np.random.default_rng(200 + seed))
    result = compute_morphism(sequence, 0.3, 1)
    assert result.diamond is not None
    for b, e in zip(result.diamond.birth.tolist(), result.diamond.death.tolist(), strict=True):
        for c in range(2, 4 * sequence.n_generations, 4):
            if b <= c < e and (b, e) != (c, c + 1):
                assert b <= c - 1
                assert e >= c + 2


@pytest.mark.parametrize("seed", range(10))
def test_the_image_is_the_rips_barcode_without_the_cokernel(seed: int) -> None:
    sequence = random_sequence(np.random.default_rng(300 + seed))
    result = compute_morphism(sequence, 0.3, 1)
    for d in (0, 1):
        rips, image = (
            bar_counter(result.bars[MorphismModule.RIPS], d),
            bar_counter(result.bars[MorphismModule.IMAGE], d),
        )
        lone = Counter(
            {(2 * t - 1, 2 * t): int(result.pointwise["cokernel"][d, t]) for t in range(1, 7)}
        )
        assert rips - image == +lone
        assert not image - rips
        # at the P steps the image is the homology of the population
        alive = np.zeros(sequence.n_steps, dtype=int)
        for (b, e), count in image.items():
            alive[b:e] += count
        np.testing.assert_array_equal(alive[0::2], result.pointwise["betti_p"][d])
        np.testing.assert_array_equal(alive[1::2], result.pointwise["rank"][d, 1:])


def square_with_a_discarded_centre() -> ZigzagSequence:
    """A square loop in P_0 and P_1; an offspring at its centre fills it in R_1 only."""
    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
    return ZigzagSequence(points, np.array([0, 0, 0, 0, 1]), np.array([2, 2, 2, 2, 1]), 1)


def test_a_hole_filled_by_a_discarded_offspring_is_in_the_kernel() -> None:
    result = compute_morphism(square_with_a_discarded_centre(), 1.1, 1)
    h1 = {name: int(result.pointwise[name][1, 1]) for name in POINTWISE_FIELDS}
    assert h1 == {
        "betti_p": 1,
        "betti_w": 1,
        "betti_c": 0,
        "rank": 0,
        "kernel": 1,
        "kernel_parents": 1,  # the loop of the parents ...
        "kernel_survivors": 1,  # ... which the survivors carry on
        "cokernel": 0,
    }
    assert bar_counter(result.bars[MorphismModule.UNION], 1) == {(0, 3): 1}
    assert bar_counter(result.bars[MorphismModule.IMAGE], 1) == {(0, 1): 1, (2, 3): 1}
    assert bar_counter(result.bars[MorphismModule.RIPS], 1) == {(0, 1): 1, (2, 3): 1}


def test_discarded_offspring_bridging_two_niches_and_alone() -> None:
    # two niches 1.6 apart; an offspring between them and one far away, both discarded
    points = np.array([[0.0, 0.0], [1.6, 0.0], [0.8, 0.0], [9.0, 0.0]])
    sequence = ZigzagSequence(points, np.array([0, 0, 1, 1]), np.array([2, 2, 1, 1]), 1)
    result = compute_morphism(sequence, 1.0, 0)
    h0 = {name: int(result.pointwise[name][0, 1]) for name in POINTWISE_FIELDS}
    assert (h0["betti_w"], h0["betti_c"]) == (2, 2)
    assert (h0["rank"], h0["kernel"], h0["cokernel"]) == (1, 1, 1)
    assert h0["kernel_parents"] == h0["kernel_survivors"] == 1
    # the image keeps both niches apart on P_0 and P_1, joined at R_1
    assert bar_counter(result.bars[MorphismModule.UNION], 0) == {(0, 3): 2}
    assert bar_counter(result.bars[MorphismModule.IMAGE], 0) == {(0, 3): 1, (0, 1): 1, (2, 3): 1}
    assert bar_counter(result.bars[MorphismModule.RIPS], 0) == {
        (0, 3): 1,
        (0, 1): 1,
        (2, 3): 1,
        (1, 2): 1,
    }


def test_diamond_lifespans() -> None:
    # initial and kept, discarded parent at R_1, kept offspring, discarded offspring
    first = np.array([0, 0, 1, 1, 3])
    last = np.array([4, 1, 4, 1, 3])
    first_z, last_z = diamond_lifespans(first, last)
    assert first_z.tolist() == [0, 0, 1, 2, 6]
    assert last_z.tolist() == [8, 3, 8, 2, 6]


def test_results_round_trip_and_summary(tmp_path: Path) -> None:
    sequence = random_sequence(np.random.default_rng(7))
    results = [compute_morphism(sequence, eps, 1) for eps in (0.2, 0.3)]
    directory = tmp_path / "analysis"
    writer = MorphismResultWriter(directory, epsilons=(0.2, 0.3), max_dimension=1)
    for index, result in enumerate(results):
        writer.add_result(index, result)
    writer.close()
    reader = MorphismResultReader(directory)
    assert reader.epsilons == [0.2, 0.3]
    assert reader.n_steps == sequence.n_steps
    assert reader.scales[1]["n_simplices"]["candidates"] > 0
    for index, result in enumerate(results):
        for d in (0, 1):
            for module in MorphismModule:
                stored = reader.bars(index, module, d)
                assert Counter(map(tuple, stored.tolist())) == bar_counter(result.bars[module], d)
            for name, values in reader.pointwise(index, d).items():
                np.testing.assert_array_equal(values, result.pointwise[name][d])
    with pytest.raises(KeyError):
        reader.pointwise(0, 2)

    bars = {m: reader.bars(1, m, 0) for m in MorphismModule}
    pointwise = reader.pointwise(1, 0)
    summary = summarize_morphism(bars, pointwise, 3)
    assert summary.modules[MorphismModule.UNION].n_bars == len(bars[MorphismModule.UNION])
    lifetimes = bars[MorphismModule.IMAGE][:, 1] - bars[MorphismModule.IMAGE][:, 0]
    assert summary.modules[MorphismModule.IMAGE].n_long == np.count_nonzero(lifetimes >= 3)
    assert summary.kernel_share == pointwise["kernel"].sum() / pointwise["betti_w"][1:].sum()
    assert summary.mean_rank == pytest.approx(pointwise["rank"][1:].mean())


def test_configuration() -> None:
    config = MorphismAnalysisConfig(epsilons=(0.3, 0.1))
    assert config.epsilons == (0.1, 0.3)
    assert config.max_dimension == 1
    stored = parse_analysis_config(MORPHISM_ANALYSIS, config.model_dump(exclude={"kind"}))
    assert stored == config
    for bad in ({"epsilons": (0.1, 0.1)}, {"epsilons": (-1.0,)}, {"epsilons": ()}):
        with pytest.raises(ValidationError):
            MorphismAnalysisConfig.model_validate(bad)
    with pytest.raises(ValidationError):
        MorphismAnalysisConfig(epsilons=(0.1,), normalization="min_max")
