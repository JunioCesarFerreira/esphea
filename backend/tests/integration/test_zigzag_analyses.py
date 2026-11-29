import uuid
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from esphea.experiments.registry import default_problem_registry
from esphea.messaging.ports import JobKind
from esphea.persistence.models import AnalysisRow
from esphea.services.analysis_execution import AnalysisExecutionService
from esphea.services.execution import RunService
from tests.integration.conftest import RecordingQueue

N_GEN = 6
ZIGZAG = {"kind": "zigzag", "epsilons": [0.3, 0.15], "max_dimension": 1, "representatives": 5}


@pytest.fixture
def experiment(
    client: TestClient,
    queue: RecordingQueue,
    run_service: RunService,
    sessions: sessionmaker[Session],
    runs_dir: Path,
) -> dict[str, Any]:
    """A completed two-run experiment; analyses execute inline when enqueued."""
    queue.executors[JobKind.RUN] = run_service
    queue.executors[JobKind.ANALYSIS] = AnalysisExecutionService(
        sessions, problems=default_problem_registry(), runs_dir=runs_dir
    )
    body = {
        "name": "zigzag",
        "problem": {"name": "dtlz2", "n_obj": 3, "k": 5},
        "algorithm": {"name": "nsga2", "pop_size": 20},
        "n_gen": N_GEN,
        "n_runs": 2,
    }
    created = client.post("/api/experiments", json=body).json()
    return dict(client.get(f"/api/experiments/{created['id']}").json())


def test_zigzag_of_a_run(client: TestClient, experiment: dict[str, Any]) -> None:
    run_id = experiment["runs"][0]["id"]
    analysis = client.post(f"/api/runs/{run_id}/analyses", json=ZIGZAG).json()
    assert analysis["config"]["epsilons"] == [0.15, 0.3]  # sorted
    url = f"/api/analyses/{analysis['id']}"
    assert client.get(url).json()["status"] == "completed"

    bars = client.get(f"{url}/zigzag/bars", params={"epsilon_index": 1, "dimension": 0}).json()
    assert bars["epsilon"] == 0.3
    assert bars["n_steps"] == 2 * N_GEN + 1
    assert bars["n_simplices"] > 0
    assert bars["representatives_skipped"] is None
    assert all(
        0 <= b < d <= bars["n_steps"] for b, d in zip(bars["birth"], bars["death"], strict=True)
    )
    long_only = client.get(
        f"{url}/zigzag/bars", params={"epsilon_index": 1, "min_lifetime": 3}
    ).json()
    assert len(long_only["bar"]) <= len(bars["bar"])

    events = client.get(f"{url}/zigzag/events", params={"epsilon_index": 1}).json()
    assert len(events["betti_p"]) == N_GEN + 1
    assert events["betti_r"][0] is None
    # Betti numbers change exactly by the births and deaths in between
    for t in range(1, N_GEN + 1):
        assert events["betti_r"][t] == (
            events["betti_p"][t - 1] + events["births_variation"][t] - events["deaths_variation"][t]
        )
        assert events["betti_p"][t] == (
            events["betti_r"][t] + events["births_selection"][t] - events["deaths_selection"][t]
        )

    index = next(i for i, r in enumerate(bars["representative"]) if r)
    bar, birth = bars["bar"][index], bars["birth"][index]
    view = client.get(
        f"{url}/zigzag/representative", params={"epsilon_index": 1, "bar": bar, "step": birth}
    ).json()
    assert view["dimension"] == 0
    assert len(view["points"]) == len(view["members"])
    vertices = {v for simplex in view["simplices"] for v in simplex}
    assert vertices <= set(view["component"]) <= set(view["members"])

    outside = client.get(
        f"{url}/zigzag/representative",
        params={"epsilon_index": 1, "bar": bar, "step": bars["death"][index]},
    )
    assert outside.status_code in (404, 422)
    assert client.get(f"{url}/series").status_code == 409  # not a topology analysis


def test_batch_over_every_run(client: TestClient, experiment: dict[str, Any]) -> None:
    created = client.post(f"/api/experiments/{experiment['id']}/analyses", json=ZIGZAG).json()
    assert len(created) == 2
    batch_ids = {a["batch_id"] for a in created}
    assert len(batch_ids) == 1
    listed = client.get(f"/api/experiments/{experiment['id']}/analyses").json()
    assert {a["id"] for a in listed} == {a["id"] for a in created}

    batch_id = batch_ids.pop()
    summary = client.get(
        f"/api/analysis-batches/{batch_id}/zigzag-summary",
        params={"epsilon_index": 0, "dimension": 1},
    ).json()
    assert summary["n_runs"] == 2
    assert summary["generation"] == list(range(N_GEN + 1))
    assert set(summary["series"]) == {
        "betti",
        "births_variation",
        "births_selection",
        "deaths_variation",
        "deaths_selection",
    }
    for quartiles in summary["series"].values():
        assert all(
            lo <= mid <= hi
            for lo, mid, hi in zip(
                quartiles["q1"], quartiles["median"], quartiles["q3"], strict=True
            )
        )

    for dimension in (0, 1):
        params = {"epsilon_index": 1, "dimension": dimension}
        diagram = client.get(
            f"/api/analysis-batches/{batch_id}/zigzag-diagram", params=params
        ).json()
        assert diagram["n_runs"] == 2
        assert diagram["n_steps"] == 2 * N_GEN + 1
        # every bar of every run, once, at its (birth, death) point
        pooled: Counter[tuple[int, int]] = Counter()
        per_run: Counter[tuple[int, int]] = Counter()
        for analysis in created:
            bars = client.get(f"/api/analyses/{analysis['id']}/zigzag/bars", params=params).json()
            points = list(zip(bars["birth"], bars["death"], strict=True))
            pooled.update(points)
            per_run.update(set(points))
        points = list(zip(diagram["birth"], diagram["death"], strict=True))
        assert dict(zip(points, diagram["count"], strict=True)) == pooled
        assert dict(zip(points, diagram["runs"], strict=True)) == per_run
        assert all(b < d <= diagram["n_steps"] for b, d in points)
    missing = client.get(
        f"/api/analysis-batches/{batch_id}/zigzag-diagram", params={"dimension": 2}
    )
    assert missing.status_code == 404


def test_union_zigzags_beside_the_rips_one(client: TestClient, experiment: dict[str, Any]) -> None:
    run_id = experiment["runs"][0]["id"]
    analyses = {}
    for middle in ("rips", "union"):
        config = ZIGZAG if middle == "rips" else {**ZIGZAG, "middle": middle}
        analysis = client.post(f"/api/runs/{run_id}/analyses", json=config).json()
        assert analysis["config"]["middle"] == middle
        analyses[middle] = f"/api/analyses/{analysis['id']}/zigzag"

    def bars(middle: str, dimension: int) -> dict[str, Any]:
        params = {"epsilon_index": 1, "dimension": dimension}
        return dict(client.get(f"{analyses[middle]}/bars", params=params).json())

    rips, union = bars("rips", 0), bars("union", 0)
    assert (rips["middle"], union["middle"]) == ("rips", "union")
    assert union["n_simplices"] < rips["n_simplices"]  # no offspring discarded at once
    loops = bars("union", 1)
    assert all(0 <= b < d for b, d in zip(loops["birth"], loops["death"], strict=True))
    groups = client.get(f"/api/experiments/{experiment['id']}/analysis-groups").json()
    assert len(groups) == 2  # the models are not summarised together

    # at R_1 the union shows the parents and the survivors only
    def population_at_r1(middle: str, components: dict[str, Any]) -> set[int]:
        bar = next(
            b
            for b, birth, death in zip(
                components["bar"], components["birth"], components["death"], strict=True
            )
            if birth <= 1 < death
        )
        params = {"epsilon_index": 1, "bar": bar, "step": 1}
        view = client.get(f"{analyses[middle]}/representative", params=params).json()
        return set(view["members"])

    assert population_at_r1("union", union) < population_at_r1("rips", rips)


def test_retired_complexes_are_read_but_not_created(
    client: TestClient, experiment: dict[str, Any], sessions: sessionmaker[Session]
) -> None:
    run_id = experiment["runs"][0]["id"]
    retired = {**ZIGZAG, "middle": "bridge_union"}
    assert client.post(f"/api/runs/{run_id}/analyses", json=retired).status_code == 422
    analysis = client.post(f"/api/runs/{run_id}/analyses", json=ZIGZAG).json()
    with sessions.begin() as session:  # as stored before the bridge complexes were retired
        session.execute(
            update(AnalysisRow)
            .where(AnalysisRow.id == uuid.UUID(analysis["id"]))
            .values(config={**analysis["config"], "middle": "bridge_union"})
        )
    listed = client.get(f"/api/runs/{run_id}/analyses")
    assert listed.status_code == 200
    assert [a["config"]["middle"] for a in listed.json()] == ["bridge_union"]


def test_zigzag_group_summary(client: TestClient, experiment: dict[str, Any]) -> None:
    url = f"/api/experiments/{experiment['id']}"
    client.post(f"{url}/analyses", json=ZIGZAG)
    # the same scales on one run, keeping fewer representatives: same group
    run_id = experiment["runs"][0]["id"]
    client.post(f"/api/runs/{run_id}/analyses", json={**ZIGZAG, "representatives": 0})

    groups = client.get(f"{url}/analysis-groups").json()
    assert len(groups) == 1
    assert groups[0]["kind"] == "zigzag"
    assert groups[0]["runs"] == 2

    summary = client.get(
        f"{url}/analysis-groups/{groups[0]['key']}/summary",
        params={"epsilon_index": 1, "dimension": 0},
    ).json()
    assert summary["generation"] == list(range(N_GEN + 1))
    assert summary["n_runs"] == [2] * (N_GEN + 1)
    assert {"betti", "births", "deaths"} <= set(summary["series"])
    totals = summary["totals"]
    assert set(totals) == {
        "births",
        "births_variation",
        "births_selection",
        "deaths",
        "deaths_variation",
        "deaths_selection",
    }
    for name in ("births", "deaths"):
        spread = totals[name]
        assert spread["q1"] <= spread["median"] <= spread["q3"]
        assert spread["median"] > 0


def test_niche_trackers_beside_the_zigzag(
    client: TestClient, experiment: dict[str, Any], runs_dir: Path
) -> None:
    created = client.post(f"/api/experiments/{experiment['id']}/analyses", json=ZIGZAG).json()
    url = f"/api/analyses/{created[0]['id']}/zigzag"

    comparison = client.get(f"{url}/trackers/comparison", params={"long_lifetime": 4}).json()
    assert comparison["n_steps"] == 2 * N_GEN + 1
    assert comparison["long_lifetime"] == 4
    methods = {m["method"]: m for m in comparison["methods"]}
    assert list(methods) == ["zigzag", "t1", "t1o", "t2"]
    zigzag = client.get(f"{url}/bars", params={"dimension": 0}).json()
    assert methods["zigzag"]["n_bars"] == len(zigzag["bar"])
    assert methods["zigzag"]["agreement_step"] == 1.0
    for row in methods.values():
        assert len(row["at_least"]) == comparison["n_steps"]
        assert row["at_least"][0] == row["n_bars"]
        assert 0 <= row["agreement_step"] <= row["agreement_generation"] <= 1

    t2 = client.get(f"{url}/trackers/t2/bars").json()
    assert t2["method"] == "t2"
    assert len(t2["birth"]) == methods["t2"]["n_bars"]
    assert all(b % 2 == 0 for b in t2["birth"])  # survivors only: births at P_t
    assert len(t2["matched_step"]) == len(t2["matched_generation"]) == len(t2["birth"])
    shown = client.get(f"{url}/trackers/t1/bars", params={"min_lifetime": 3}).json()
    assert all(d - b >= 3 for b, d in zip(shown["birth"], shown["death"], strict=True))
    assert client.get(f"{url}/trackers/t3/bars").status_code == 422

    batch = client.get(
        f"/api/analysis-batches/{created[0]['batch_id']}/tracker-comparison",
        params={"epsilon_index": 1},
    ).json()
    assert (batch["n_runs"], batch["skipped"], batch["epsilon"]) == (2, 0, 0.3)
    assert set(batch["methods"]) == {"zigzag", "t1", "t1o", "t2"}
    assert all(len(values) == 2 for values in batch["methods"]["t1"].values())

    [group] = client.get(f"/api/experiments/{experiment['id']}/analysis-groups").json()
    grouped = client.get(
        f"/api/experiments/{experiment['id']}/analysis-groups/{group['key']}/tracker-comparison"
    ).json()
    assert grouped["n_runs"] == 2

    # results written before the trackers existed have no trackers file
    analysis = client.get(f"/api/analyses/{created[0]['id']}").json()
    (results,) = runs_dir.glob(f"*/analyses/{analysis['id']}/*/trackers.parquet")
    results.unlink()
    missing = client.get(f"{url}/trackers/comparison")
    assert missing.status_code == 404
    assert "run it again" in missing.text
    partial = client.get(f"/api/analysis-batches/{created[0]['batch_id']}/tracker-comparison")
    assert (partial.json()["n_runs"], partial.json()["skipped"]) == (1, 1)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"normalization": "min_max"}, "inclusions"),
        ({"epsilons": [0.1, 0.1]}, "distinct"),
        ({"epsilons": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}, "at most 5"),
    ],
)
def test_invalid_zigzag_configurations(
    client: TestClient, experiment: dict[str, Any], overrides: dict[str, Any], message: str
) -> None:
    run_id = experiment["runs"][0]["id"]
    response = client.post(f"/api/runs/{run_id}/analyses", json={**ZIGZAG, **overrides})
    assert response.status_code == 422
    assert message in response.text


def test_sparse_snapshots_cannot_be_zigzagged(
    client: TestClient, queue: RecordingQueue, run_service: RunService
) -> None:
    queue.executors[JobKind.RUN] = run_service
    body = {
        "name": "sparse",
        "algorithm": {"name": "nsga2", "pop_size": 12},
        "n_gen": 4,
        "snapshots": {"every": 2},
    }
    experiment = client.post("/api/experiments", json=body).json()
    run_id = experiment["runs"][0]["id"]
    response = client.post(f"/api/runs/{run_id}/analyses", json=ZIGZAG)
    assert response.status_code == 422
    assert "every generation" in response.text


def test_suggested_scales(client: TestClient, experiment: dict[str, Any]) -> None:
    run_id = experiment["runs"][0]["id"]
    suggestion = client.get(
        f"/api/runs/{run_id}/epsilon-suggestion", params={"point_cloud": "merged"}
    ).json()
    scales = suggestion["suggested_scales"]
    assert scales == sorted(scales)
    assert len(scales) == 3
    # based on the population's spacing, wider than the parent-offspring spacing of R_t
    assert scales[0] > suggestion["median_nearest_neighbour"]


MORPHISM = {"kind": "morphism", "epsilons": [0.3, 0.15], "max_dimension": 1}


def test_morphism_of_every_run(client: TestClient, experiment: dict[str, Any]) -> None:
    url = f"/api/experiments/{experiment['id']}"
    created = client.post(f"{url}/analyses", json=MORPHISM).json()
    assert len(created) == 2
    assert {a["status"] for a in created} == {"completed"}
    analysis = f"/api/analyses/{created[0]['id']}"
    params = {"epsilon_index": 1, "dimension": 0}

    pointwise = client.get(f"{analysis}/morphism/pointwise", params=params).json()
    assert pointwise["epsilon"] == 0.3
    assert pointwise["generation"] == list(range(N_GEN + 1))
    for t in range(1, N_GEN + 1):
        assert pointwise["rank"][t] + pointwise["kernel"][t] == pointwise["betti_w"][t]
        assert pointwise["rank"][t] + pointwise["cokernel"][t] == pointwise["betti_c"][t]

    bars = {
        module: client.get(f"{analysis}/morphism/bars", params={**params, "module": module}).json()
        for module in ("union", "image", "rips")
    }
    assert bars["rips"]["n_steps"] == 2 * N_GEN + 1
    # the image is the rips barcode without the bars of the cokernel
    assert len(bars["rips"]["bar"]) - len(bars["image"]["bar"]) == sum(pointwise["cokernel"])
    listed = client.get(f"/api/runs/{experiment['runs'][0]['id']}/analyses").json()
    assert [a["kind"] for a in listed] == ["morphism"]
    long_only = client.get(
        f"{analysis}/morphism/bars", params={**params, "module": "union", "min_lifetime": 3}
    ).json()
    assert all(d - b >= 3 for b, d in zip(long_only["birth"], long_only["death"], strict=True))
    assert set(long_only["birth_cause"]) <= {"initial", "variation", "selection"}

    summary = client.get(f"{analysis}/morphism/summary", params=params).json()
    assert summary["modules"]["union"]["n_bars"] == len(bars["union"]["bar"])
    assert summary["mean_kernel"] == pytest.approx(sum(pointwise["kernel"]) / N_GEN)

    batch = client.get(
        f"/api/analysis-batches/{created[0]['batch_id']}/morphism-summary", params=params
    ).json()
    assert batch["n_runs"] == 2
    assert [run["run_index"] for run in batch["runs"]] == [0, 1]
    assert set(batch["series"]) >= {"kernel", "cokernel", "rank", "betti_w", "betti_c"}
    assert len(batch["series"]["kernel"]["median"]) == N_GEN + 1

    [group] = client.get(f"{url}/analysis-groups").json()
    assert group["kind"] == "morphism"
    grouped = client.get(f"{url}/analysis-groups/{group['key']}/summary", params=params).json()
    assert grouped["n_runs"] == [2] * (N_GEN + 1)
    assert "kernel" in grouped["series"]
    # W_t, C_t and phi_t only exist from generation 1 on; the population from generation 0
    assert grouped["series"]["kernel"]["median"][0] is None
    assert grouped["series"]["betti_w"]["median"][0] is None
    assert grouped["series"]["betti_p"]["median"][0] is not None
    assert set(grouped["totals"]) == {"kernel", "kernel_parents", "kernel_survivors", "cokernel"}
    kernels = sorted(
        sum(
            client.get(f"/api/analyses/{a['id']}/morphism/pointwise", params=params).json()[
                "kernel"
            ]
        )
        for a in created
    )
    assert grouped["totals"]["kernel"]["median"] == pytest.approx(sum(kernels) / 2)

    # zigzag endpoints refuse a morphism analysis
    assert client.get(f"{analysis}/zigzag/bars").status_code == 409


def test_invalid_morphism_configuration(client: TestClient, experiment: dict[str, Any]) -> None:
    run_id = experiment["runs"][0]["id"]
    response = client.post(
        f"/api/runs/{run_id}/analyses", json={**MORPHISM, "normalization": "min_max"}
    )
    assert response.status_code == 422
    assert "inclusions" in response.text
