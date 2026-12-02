#!/usr/bin/env python3
"""Build the Zenodo deposit of the experimental data from ``data/`` and the database.

The bundle is a flat directory of a few large archives, a README and checksums (Zenodo
accepts at most 100 files per record). Archive members keep their paths relative to
``data/``, so extracting every archive into an empty ``data/`` directory and restoring the
database dump reproduces the platform's state.

Only what the database references is packed: the current attempt of every completed run
and of every completed analysis. Directories of deleted runs, superseded attempts and
failed or cancelled analyses are left out and listed in ``inventory.json``.

By default the platform state is the live one: the database is read through the ``postgres``
service of docker-compose (``make up``) and the runs from ``data/runs``. To pack a staged state
instead (``stage_platform.py``: a backup merged with the live platform), pass
``--platform-data`` and ``--pg-container``. The study (``data/rq-study``) is always read from
``data/``.

Usage:
    python3 tools/zenodo/build_bundle.py [--out DIR] [--dry-run]
        [--platform-data DIR --pg-container NAME] [--protocol FILE]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"
STUDY = DATA / "rq-study"
COMPOSE = ["docker", "compose", "-f", str(REPO / "docker-compose.yml")]
# Where the database is read from: the docker-compose service, or a staged container
# (--pg-container). Set once in main().
DB_EXEC = [*COMPOSE, "exec", "-T", "postgres"]
PLATFORM = DATA  # root of the platform's runs/ (--platform-data)
STAGE_SOURCES = "sources.json"  # written by stage_platform.py next to the staged data/
# The protocol of campaign 4 lives with the manuscripts, outside this repository.
PROTOCOL = REPO.parent / "ESPHEA-Overleaf" / "analysis" / "proposta-experimental-validacao-zigzag.md"
# The platform database was reset after the backup of 2026-11-29 (about 15:00 UTC); the
# experiments created later are the DTLZ2 runs of the morphism manuscript.
PLATFORM_RESET = "2026-11-29 15:00:00+00"
ZSTD = "zstd -T0 -10"
METADATA_FILES = ("README.md", "inventory.json", "SHA256SUMS")
CACHES = ("__pycache__", ".ruff_cache", ".mypy_cache", ".pytest_cache", ".ipynb_checkpoints")


@dataclass
class RunGroup:
    archive: str
    description: str
    accepts: Callable[[str, str], bool]  # (name, created_at)
    experiments: dict[str, str] = field(default_factory=dict)  # id -> name
    members: list[str] = field(default_factory=list)


# Platform experiments are grouped by name and creation time, first match wins.
RUN_GROUPS = [
    RunGroup(
        "runs-morphism-dtlz2.tar",
        "DTLZ2 experiments (M = 3, 5; NSGA-II, NSGA-III, SMS-EMOA; 5 runs of 250 generations)"
        " created after the platform reset of 2026-11-29, analysed with the union zigzag and"
        " the comparison morphism in the morphism manuscript. Two leftovers are kept: an SMS-EMOA"
        " experiment on DTLZ2 with M = 3 and population 212, created by mistake (it was meant to"
        " be M = 5) and analysed at the M = 5 scales; and, for NSGA-II with M = 5 and population"
        " 212, a first morphism batch without normalization, superseded by one with ideal-nadir"
        " normalization like the others.",
        lambda name, created: created >= PLATFORM_RESET,
    ),
    RunGroup(
        "runs-replication.tar",
        "Replication batch (`RQ rep *`, base seed + 1000) and the re-runs with the original seed"
        " (`RQ repro *`).",
        lambda name, created: name.startswith(("RQ rep ", "RQ repro ")),
    ),
    RunGroup(
        "runs-dtlz2h.tar",
        "DTLZ2-H batch (`RQ dtlz2h-*`): DTLZ2 with a dominated 20° cap, a front with one hole.",
        lambda name, created: name.startswith("RQ dtlz2h-"),
    ),
    RunGroup(
        "runs-study.tar",
        "Study batches 1 and 2 (`RQ <problem>-<algorithm>[-variant]`).",
        lambda name, created: name.startswith("RQ "),
    ),
    RunGroup(
        "runs-demo.tar",
        "Small exploratory experiments created through the user interface.",
        lambda name, created: True,
    ),
]


# ---------------------------------------------------------------- helpers


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def psql() -> list[str]:
    return [*DB_EXEC, "psql", "-U", "esphea", "-d", "esphea"]


def query(sql: str) -> list[list[str]]:
    out = subprocess.run(
        [*psql(), "-At", "-F", "\t", "-c", sql], check=True, capture_output=True, text=True
    ).stdout
    return [line.split("\t") for line in out.splitlines() if line]


def tree_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        total += sum((Path(root) / f).stat().st_size for f in files)
    return total


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    raise AssertionError


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def tar(out: Path, members: list[str], *, compress: bool = False, exclude: list[str] = (),
        root: Path = DATA) -> None:
    """Archive ``members`` (paths relative to ``root``, a ``data/`` directory) into ``out``."""
    with tempfile.NamedTemporaryFile("w", suffix=".lst", delete=False) as lst:
        lst.write("\n".join(sorted(members)) + "\n")
    cmd = ["tar", "--create", "--format=pax", "--sort=name", "--owner=0", "--group=0",
           "--numeric-owner", "--file", str(out), "-C", str(root)]
    if compress:
        cmd += ["--use-compress-program", ZSTD]
    cmd += ["--no-anchored", *(f"--exclude={c}" for c in CACHES), "--exclude=*.pyc", "--anchored"]
    cmd += [f"--exclude={e}" for e in exclude]
    cmd += ["--files-from", lst.name]
    try:
        subprocess.run(cmd, check=True)
    finally:
        os.unlink(lst.name)


# ---------------------------------------------------------------- plan


def plan() -> dict:
    """Decide what goes into each archive; touches nothing."""
    runs = query(
        "select r.id, r.attempt, r.status, e.id, e.name, e.created_at from runs r"
        " join experiments e on e.id = r.experiment_id order by e.created_at, r.index"
    )
    analyses = query("select id, run_id, attempt, status, kind from analyses order by created_at")

    known_runs: set[str] = set()
    skipped_runs = []
    for run_id, attempt, status, experiment_id, name, created in runs:
        known_runs.add(run_id)
        path = f"runs/{run_id}/attempt-{attempt}"
        if status != "completed":
            skipped_runs.append({"run": run_id, "status": status})
            continue
        if not (PLATFORM / path).is_dir():
            sys.exit(f"completed run {run_id} has no snapshots at {PLATFORM / path}")
        group = next(g for g in RUN_GROUPS if g.accepts(name, created))
        group.experiments[experiment_id] = name
        group.members.append(path)

    analysis_members, skipped_analyses, kinds = [], [], {}
    for analysis_id, run_id, attempt, status, kind in analyses:
        path = f"runs/{run_id}/analyses/{analysis_id}/attempt-{attempt}"
        if status != "completed":
            skipped_analyses.append({"analysis": analysis_id, "kind": kind, "status": status})
            continue
        if not (PLATFORM / path).is_dir():
            sys.exit(f"completed analysis {analysis_id} has no output at {PLATFORM / path}")
        analysis_members.append(path)
        kinds[kind] = kinds.get(kind, 0) + 1

    # Whatever data/runs holds beyond the referenced paths stays out of the bundle.
    referenced = {m for g in RUN_GROUPS for m in g.members} | set(analysis_members)
    orphan_dirs, stale_attempts, stale_bytes = 0, 0, 0
    for run_dir in sorted((PLATFORM / "runs").iterdir()):
        if run_dir.name not in known_runs:
            orphan_dirs += 1
            stale_bytes += tree_size(run_dir)
            continue
        for attempt_dir in run_dir.glob("attempt-*"):
            if f"runs/{run_dir.name}/{attempt_dir.name}" not in referenced:
                stale_attempts += 1
                stale_bytes += tree_size(attempt_dir)
        for attempt_dir in run_dir.glob("analyses/*/attempt-*"):
            if str(attempt_dir.relative_to(PLATFORM)) not in referenced:
                stale_attempts += 1
                stale_bytes += tree_size(attempt_dir)

    for group in RUN_GROUPS:
        group.members.sort()
    return {
        "analysis_members": analysis_members,
        "analysis_kinds": kinds,
        "excluded": {
            "unreferenced_run_directories": orphan_dirs,
            "unreferenced_attempt_directories": stale_attempts,
            "unreferenced_bytes": stale_bytes,
            "runs_not_completed": skipped_runs,
            "analyses_not_completed": skipped_analyses,
        },
    }


# ---------------------------------------------------------------- build steps


def dump_database(out: Path) -> None:
    log(f"  {out.name}")
    with out.open("wb") as f:
        dump = subprocess.Popen(
            [*DB_EXEC, "pg_dump", "-U", "esphea", "-d", "esphea",
             "--no-owner", "--no-privileges"],
            stdout=subprocess.PIPE,
        )
        subprocess.run(ZSTD.split() + ["-q", "-c"], stdin=dump.stdout, stdout=f, check=True)
        dump.stdout.close()
        if dump.wait():
            sys.exit("pg_dump failed")


def export_tables(out: Path) -> None:
    log(f"  {out.name}")
    tables = {
        "experiments": "select * from experiments order by created_at",
        "runs": "select * from runs order by experiment_id, index",
        "run_metrics": "select * from run_metrics order by run_id, generation",
        "analyses": "select * from analyses order by created_at",
    }
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for table, sql in tables.items():
            with zf.open(f"db-tables/{table}.csv", "w", force_zip64=True) as member:
                proc = subprocess.Popen(
                    [*psql(), "-c", f"copy ({sql}) to stdout with csv header"],
                    stdout=subprocess.PIPE,
                )
                shutil.copyfileobj(proc.stdout, member, 1 << 20)
                if proc.wait():
                    sys.exit(f"export of {table} failed")


def zip_study(out: Path, protocol: Path | None) -> None:
    log(f"  {out.name}")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in ("README.md", "c3_predictions.md"):
            zf.write(STUDY / name, f"rq-study/{name}")
        if protocol is not None:
            zf.write(protocol, f"rq-study/protocol/{protocol.name}")
        for folder in ("scripts", "results"):
            for path in sorted((STUDY / folder).rglob("*")):
                if path.is_file() and not set(CACHES) & set(path.parts) and path.suffix != ".pyc":
                    zf.write(path, str(path.relative_to(DATA)))


def sha256sums(out_dir: Path, files: list[Path]) -> None:
    log("  SHA256SUMS")
    result = subprocess.run(
        ["sha256sum", *[f.name for f in files]], cwd=out_dir, check=True,
        capture_output=True, text=True,
    )
    (out_dir / "SHA256SUMS").write_text(result.stdout)


def render_readme(out: Path, inventory: dict, descriptions: dict[str, str]) -> None:
    rows = [
        f"| `{name}` | {human(info['bytes'])} | {descriptions[name]} |"
        for name, info in inventory["files"].items()
    ] + [f"| `{name}` | | {descriptions[name]} |" for name in METADATA_FILES]
    groups = [
        f"| `{g['archive']}` | {g['experiments']} | {g['runs']} |" for g in inventory["run_groups"]
    ]
    ex = inventory["excluded"]
    src = inventory["platform_sources"]
    sources = "" if src is None else (
        "The database and `runs/` merge two states of the platform: the backup of"
        f" {src['backup']['directory'].removeprefix('esphea-db-backup-')}"
        f" ({src['backup']['rows']['experiments']} experiments,"
        f" {src['backup']['rows']['runs']} runs), taken before the platform was reset, and the"
        f" experiments created afterwards ({src['live']['rows']['experiments']} experiments,"
        f" {src['live']['rows']['runs']} runs, staged {src['staged']})."
    )
    text = (HERE / "DATASET_README.md").read_text()
    for key, value in {
        "CREATED": inventory["created"],
        "COMMIT": inventory["source"]["commit"],
        "DIRTY": " (with uncommitted changes)" if inventory["source"]["dirty"] else "",
        "ALEMBIC": inventory["source"]["alembic_revision"],
        "SOURCES": sources,
        "FILES_TABLE": "\n".join(rows),
        "GROUPS_TABLE": "\n".join(groups),
        "ANALYSES": ", ".join(f"{n} `{k}`" for k, n in sorted(inventory["analysis_kinds"].items())),
        "EXCLUDED": (
            f"{ex['unreferenced_run_directories']} run directories that are no longer in the"
            f" database and {ex['unreferenced_attempt_directories']} superseded or unfinished"
            f" attempt directories ({human(ex['unreferenced_bytes'])}) were left out;"
            f" {len(ex['runs_not_completed'])} runs and {len(ex['analyses_not_completed'])}"
            " analyses that did not complete keep their database rows but no files."
        ),
    }.items():
        text = text.replace("{{" + key + "}}", value)
    out.write_text(text)


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=REPO / "dist" / "zenodo",
                        help="output directory, must be empty (default: dist/zenodo)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would be packed and exit")
    parser.add_argument("--platform-data", type=Path,
                        help="data/ directory of a staged platform (default: data/)")
    parser.add_argument("--pg-container", help="container of the staged database"
                        " (default: the postgres service of docker-compose)")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL,
                        help="protocol of campaign 4, shipped in rq-study/protocol/"
                        f" (default: {PROTOCOL})")
    args = parser.parse_args()
    if (args.platform_data is None) != (args.pg_container is None):
        parser.error("--platform-data and --pg-container go together")
    global DB_EXEC, PLATFORM
    sources = None
    if args.pg_container:
        DB_EXEC = ["docker", "exec", "-i", args.pg_container]
        PLATFORM = args.platform_data.resolve()
        staged = PLATFORM.parent / STAGE_SOURCES
        sources = json.loads(staged.read_text()) if staged.exists() else None
    protocol = args.protocol.resolve() if args.protocol.exists() else None
    if protocol is None:
        log(f"warning: no protocol at {args.protocol}; the bundle will not carry it")

    log("Reading the database...")
    p = plan()
    sizes = {g.archive: sum(tree_size(PLATFORM / m) for m in g.members) for g in RUN_GROUPS}
    sizes["platform-analyses.tar"] = sum(tree_size(PLATFORM / m) for m in p["analysis_members"])
    for g in RUN_GROUPS:
        log(f"  {g.archive:24} {len(g.experiments):3} experiments {len(g.members):5} runs"
            f"  {human(sizes[g.archive])}")
    log(f"  {'platform-analyses.tar':24} {len(p['analysis_members']):5} analyses"
        f"  {human(sizes['platform-analyses.tar'])}")
    ex = p["excluded"]
    log(f"  excluded: {ex['unreferenced_run_directories']} unreferenced run directories,"
        f" {ex['unreferenced_attempt_directories']} unreferenced attempts"
        f" ({human(ex['unreferenced_bytes'])}); {len(ex['runs_not_completed'])} runs and"
        f" {len(ex['analyses_not_completed'])} analyses not completed")
    work = STUDY / "work"
    big = tree_size(work / "c3") + tree_size(work / "c4" / "runs")
    log(f"  rq-study: c3 runs {human(tree_size(work / 'c3'))},"
        f" c4 runs {human(tree_size(work / 'c4' / 'runs'))},"
        f" other work {human(tree_size(work) - big)},"
        f" scripts+results {human(tree_size(STUDY / 'scripts') + tree_size(STUDY / 'results'))}")
    if args.dry_run:
        return

    out: Path = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    if git("status", "--porcelain"):
        log("warning: the working tree has uncommitted changes; the README will say so")

    descriptions = {
        "README.md": "This file.",
        "inventory.json": "Machine-readable inventory: source commit, archive contents, exclusions.",
        "SHA256SUMS": "SHA-256 checksums of every other file (`sha256sum -c SHA256SUMS`).",
        "esphea-db.sql.zst": "PostgreSQL dump of the platform (`pg_dump`, plain SQL, zstd).",
        "db-tables.zip": "The four database tables as CSV (configurations, seeds, per-generation"
        " indicators, analysis configurations).",
        "platform-analyses.tar": "Outputs of the completed platform analyses"
        " (`runs/<run>/analyses/<analysis>/attempt-<n>/`).",
        "rq-study-scripts-results.zip": "Analysis scripts, aggregated JSON results, figures,"
        " the pre-registration of campaign 3 and the protocol and manifest of campaign 4"
        " (`rq-study/`).",
        "rq-study-c3-runs.tar": "Campaign 3 (held-out, pre-registered): plan and snapshots of"
        " every run (`rq-study/work/c3/`).",
        "rq-study-c4-runs.tar": "Campaign 4 (written protocol, common variation operators):"
        " snapshots, indicators and zigzag, union-zigzag and morphism analyses of every run of"
        " the pilot and development stages (`rq-study/work/c4/runs/`).",
        "rq-study-work.tar.zst": "Per-run intermediate outputs of the study scripts"
        " (`rq-study/work/` except `c3/` and `c4/runs/`), including campaign 3b, the campaign-3"
        " pilot and the ledger, replay and reports of campaign 4.",
    }
    descriptions.update({g.archive: g.description for g in RUN_GROUPS})

    log(f"Writing {out}")
    dump_database(out / "esphea-db.sql.zst")
    export_tables(out / "db-tables.zip")
    for g in RUN_GROUPS:
        if g.members:
            log(f"  {g.archive}")
            tar(out / g.archive, g.members, root=PLATFORM)
    log("  platform-analyses.tar")
    tar(out / "platform-analyses.tar", p["analysis_members"], root=PLATFORM)
    zip_study(out / "rq-study-scripts-results.zip", protocol)
    log("  rq-study-c3-runs.tar")
    tar(out / "rq-study-c3-runs.tar", ["rq-study/work/c3"])
    log("  rq-study-c4-runs.tar")
    tar(out / "rq-study-c4-runs.tar", ["rq-study/work/c4/runs"])
    log("  rq-study-work.tar.zst")
    tar(out / "rq-study-work.tar.zst", ["rq-study/work"], compress=True,
        exclude=["rq-study/work/c3", "rq-study/work/c4/runs"])

    archives = sorted(f for f in out.iterdir() if f.is_file())
    inventory = {
        "created": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "source": {
            "repository": "https://github.com/JunioCesarFerreira/esphea",
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
            "alembic_revision": query("select version_num from alembic_version")[0][0],
        },
        "run_groups": [
            {"archive": g.archive, "experiments": len(g.experiments), "runs": len(g.members),
             "experiment_ids": g.experiments}
            for g in RUN_GROUPS if g.members
        ],
        "analysis_kinds": p["analysis_kinds"],
        "excluded": p["excluded"],
        "platform_sources": sources,
        "protocol": protocol.name if protocol else None,
    }
    inventory["files"] = {f.name: {"bytes": f.stat().st_size} for f in archives}
    (out / "inventory.json").write_text(json.dumps(inventory, indent=1) + "\n")
    render_readme(out / "README.md", inventory, descriptions)
    sha256sums(out, sorted(f for f in out.iterdir() if f.is_file()))

    total = sum(f.stat().st_size for f in out.iterdir())
    log(f"Done: {len(list(out.iterdir()))} files, {human(total)} in {out}")


if __name__ == "__main__":
    main()
