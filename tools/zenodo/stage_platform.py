#!/usr/bin/env python3
"""Stage the platform state of the deposit: a backup merged with the live platform.

The platform database and ``data/runs`` were reset after a backup (a directory with
``esphea-db.sql.zst``, ``data-runs.tar.zst`` and ``SHA256SUMS``). This script rebuilds one
platform state that holds both, without touching the live platform:

1. checks the backup against its checksums;
2. starts a throw-away PostgreSQL container (same image as docker-compose) and restores the
   backup dump into it;
3. dumps the rows of the live database (data only, same Alembic revision required) and appends
   them, so the staged database holds the experiments of both;
4. extracts the backup's ``runs/`` into ``<stage>/data/`` and hard-links the live
   ``data/runs/<run>`` directories next to them (run ids must not collide).

The live rows are dumped before their files are linked: an analysis that completes in between
is still ``running`` in the staged database and is left out of the bundle.

Then build the bundle from the staged state:
    python3 tools/zenodo/build_bundle.py --platform-data <stage>/data --pg-container <name>

Usage:
    python3 tools/zenodo/stage_platform.py --backup DIR [--stage DIR] [--container NAME]
    python3 tools/zenodo/stage_platform.py --clean [--stage DIR] [--container NAME]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"
COMPOSE = ["docker", "compose", "-f", str(REPO / "docker-compose.yml")]
LIVE_PSQL = [*COMPOSE, "exec", "-T", "postgres", "psql", "-U", "esphea", "-d", "esphea"]
DEFAULT_STAGE = REPO / "dist" / "zenodo-stage"
DEFAULT_CONTAINER = "esphea-zenodo-pg"


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kwargs)


def scalar(psql: list[str], sql: str) -> str:
    return run([*psql, "-At", "-c", sql], capture_output=True, text=True).stdout.strip()


def counts(psql: list[str]) -> dict[str, int]:
    return {t: int(scalar(psql, f"select count(*) from {t}"))
            for t in ("experiments", "runs", "run_metrics", "analyses")}


def postgres_image() -> str:
    config = json.loads(run([*COMPOSE, "config", "--format", "json"],
                            capture_output=True, text=True).stdout)
    return config["services"]["postgres"]["image"]


def container_exists(name: str) -> bool:
    out = run(["docker", "ps", "-a", "--filter", f"name=^{name}$", "--format", "{{.Names}}"],
              capture_output=True, text=True).stdout
    return bool(out.strip())


def start_container(name: str) -> list[str]:
    if container_exists(name):
        sys.exit(f"container {name} exists; remove it with --clean first")
    image = postgres_image()
    log(f"Starting {name} ({image})")
    run(["docker", "run", "-d", "--name", name, "-e", "POSTGRES_USER=esphea",
         "-e", "POSTGRES_PASSWORD=esphea", "-e", "POSTGRES_DB=esphea", image],
        stdout=subprocess.DEVNULL)
    for _ in range(120):
        ready = subprocess.run(["docker", "exec", name, "pg_isready", "-U", "esphea", "-d", "esphea"],
                               capture_output=True)
        if ready.returncode == 0:
            # The entrypoint restarts the server once after initdb; wait for the final one.
            time.sleep(2)
            if subprocess.run(["docker", "exec", name, "pg_isready", "-U", "esphea"],
                              capture_output=True).returncode == 0:
                return ["docker", "exec", "-i", name, "psql", "-U", "esphea", "-d", "esphea"]
        time.sleep(1)
    sys.exit(f"{name} did not become ready")


def pipe(producer: list[str], consumer: list[str]) -> None:
    first = subprocess.Popen(producer, stdout=subprocess.PIPE)
    run(consumer, stdin=first.stdout, stdout=subprocess.DEVNULL)
    first.stdout.close()
    if first.wait():
        sys.exit(f"{' '.join(producer[:3])} failed")


def clean(stage: Path, container: str) -> None:
    if container_exists(container):
        log(f"Removing container {container}")
        run(["docker", "rm", "-f", container], stdout=subprocess.DEVNULL)
    if stage.exists():
        log(f"Removing {stage}")
        shutil.rmtree(stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--backup", type=Path, help="directory with esphea-db.sql.zst,"
                        " data-runs.tar.zst and SHA256SUMS")
    parser.add_argument("--stage", type=Path, default=DEFAULT_STAGE,
                        help=f"staging directory (default: {DEFAULT_STAGE.relative_to(REPO)})")
    parser.add_argument("--container", default=DEFAULT_CONTAINER,
                        help=f"name of the throw-away database container (default: {DEFAULT_CONTAINER})")
    parser.add_argument("--clean", action="store_true", help="remove the container and the stage")
    args = parser.parse_args()
    stage: Path = args.stage.resolve()
    if args.clean:
        clean(stage, args.container)
        return
    if args.backup is None:
        parser.error("--backup is required")
    backup: Path = args.backup.resolve()
    if stage.exists() and any(stage.iterdir()):
        sys.exit(f"{stage} is not empty; remove it with --clean first")

    log(f"Checking {backup}")
    run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=backup)

    live_revision = scalar(LIVE_PSQL, "select version_num from alembic_version")
    live_counts = counts(LIVE_PSQL)
    live_experiments = scalar(LIVE_PSQL, "select string_agg(id::text, ',' order by created_at)"
                              " from experiments").split(",")
    stage.mkdir(parents=True, exist_ok=True)

    # 1. Database: backup, then the live rows.
    psql = start_container(args.container)
    log("Restoring the backup dump")
    pipe(["zstd", "-dc", str(backup / "esphea-db.sql.zst")],
         [*psql, "-q", "-v", "ON_ERROR_STOP=1"])
    backup_revision = scalar(psql, "select version_num from alembic_version")
    if backup_revision != live_revision:
        sys.exit(f"Alembic revisions differ: backup {backup_revision}, live {live_revision}")
    backup_counts = counts(psql)
    log("Appending the live rows")
    with tempfile.NamedTemporaryFile(suffix=".sql", dir=stage, delete=False) as dump:
        run([*COMPOSE, "exec", "-T", "postgres", "pg_dump", "-U", "esphea", "-d", "esphea",
             "--data-only", "--no-owner", "--no-privileges", "--exclude-table=alembic_version"],
            stdout=dump)
    try:
        with open(dump.name, "rb") as f:
            run([*psql, "-q", "-v", "ON_ERROR_STOP=1"], stdin=f, stdout=subprocess.DEVNULL)
    finally:
        Path(dump.name).unlink()
    merged_counts = counts(psql)
    for table, n in merged_counts.items():
        if n != backup_counts[table] + live_counts[table]:
            sys.exit(f"{table}: {n} rows after the merge, expected"
                     f" {backup_counts[table]} + {live_counts[table]}")

    # 2. Files: backup runs, then hard links to the live runs.
    data = stage / "data"
    data.mkdir()
    log("Extracting the backup runs")
    run(["tar", "--zstd", "-xf", str(backup / "data-runs.tar.zst"), "-C", str(data)])
    live_dirs = sorted(p for p in (DATA / "runs").iterdir() if p.is_dir())
    collisions = [p.name for p in live_dirs if (data / "runs" / p.name).exists()]
    if collisions:
        sys.exit(f"run ids in both the backup and the live platform: {collisions[:5]}")
    log(f"Linking {len(live_dirs)} live run directories")
    run(["cp", "-al", *map(str, live_dirs), str(data / "runs")])

    sources = {
        "staged": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "alembic_revision": live_revision,
        "backup": {
            "directory": backup.name,
            "sha256": dict(reversed(line.split()) for line in
                           (backup / "SHA256SUMS").read_text().splitlines() if line),
            "rows": backup_counts,
        },
        "live": {"rows": live_counts, "experiment_ids": live_experiments},
        "merged": {"rows": merged_counts},
    }
    (stage / "sources.json").write_text(json.dumps(sources, indent=1) + "\n")
    log(f"Staged: backup {backup_counts}, live {live_counts}")
    log("Build the bundle with:\n  python3 tools/zenodo/build_bundle.py"
        f" --platform-data {data} --pg-container {args.container}")


if __name__ == "__main__":
    main()
