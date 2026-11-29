# ESPHEA experimental data

Population snapshots, per-generation indicators, zigzag-persistence analyses and analysis
scripts behind the ESPHEA study of persistent homology in evolutionary algorithms.

- **Code:** <https://github.com/JunioCesarFerreira/esphea>, commit `{{COMMIT}}`{{DIRTY}}
- **Database schema:** Alembic revision `{{ALEMBIC}}`
- **Bundle created:** {{CREATED}}
- **License:** CC BY 4.0 (data, results, figures); the scripts in `rq-study-scripts-results.zip` are MIT,
  like the code repository.

## Files

| File | Size | Contents |
|---|---|---|
{{FILES_TABLE}}

Every archive stores its members relative to the platform's `data/` directory (`runs/…`,
`rq-study/…`), so all of them can be extracted into the same directory.

## Two sources of runs

**Platform runs** were executed through the ESPHEA API and workers. Their configuration, seed
and status live in the database; their snapshots live in `runs/<run-id>/attempt-<n>/`, where
`<run-id>` is `runs.id` and `<n>` is `runs.attempt`. The run archives split the experiments by
batch:

| Archive | Experiments | Runs |
|---|---|---|
{{GROUPS_TABLE}}

`inventory.json` lists the experiments (id and name) in each archive. The completed platform analyses
({{ANALYSES}}) are in `platform-analyses.tar`; their configurations are in the `analyses` table.

**Campaign 3** (held-out, pre-registered in `rq-study/c3_predictions.md`) was executed with the
platform's run executor directly, without database or queue, by `rq-study/scripts/c3_run.py`.
`rq-study/work/c3/plan.json` maps every configuration key to its problem, algorithm, number of
runs and base seed; `rq-study/work/c3/runs/<key>/<index>/` holds the snapshots and a
`metrics.json` with the seed and the per-generation indicators. Campaign 3b and the campaign-3
pilot follow the same layout under `rq-study/work/c3b/` and `rq-study/work/c3pilot/` in
`rq-study-work.tar.zst`.

## Snapshot format

Each `attempt-<n>/` (or campaign-3 run directory) holds zstd-compressed `part-*.parquet` files
and a `meta.json` with the schema version, the number of variables and objectives and the
floating-point precision. Every stored generation `t` contributes one row per individual of the
parent pool `P_t` and of the offspring `Q_t` (`P_0` alone for generation 0):

| Column | Meaning |
|---|---|
| `generation` | generation index `t` |
| `individual_id` | run-unique identity of the individual (schema ≥ 2) |
| `role` | 0 = parent pool `P_t`, 1 = offspring `Q_t` |
| `index` | position within its role |
| `survived` | selected into `P_{t+1}` |
| `rank` | non-domination rank in the survival (−1 if discarded) |
| `times_selected` | matings the individual took part in (parent rows) |
| `parent_a`, `parent_b` | indices into `P_t` (offspring rows, −1 otherwise) |
| `mutated` | mutation changed the offspring |
| `x_0 … x_{n-1}` | decision variables (when `meta.json` has `decision_variables: true`) |
| `f_0 … f_{m-1}` | objectives |

The reader is `esphea.experiments.storage` in the code repository.

## Restoring the platform state

```sh
DL=/path/to/the/downloaded/files
(cd "$DL" && sha256sum -c SHA256SUMS)
git clone https://github.com/JunioCesarFerreira/esphea && cd esphea
git checkout {{COMMIT}}
mkdir -p data
for f in "$DL"/runs-*.tar "$DL"/platform-analyses.tar "$DL"/rq-study-c3-runs.tar; do
  tar -xf "$f" -C data
done
tar --zstd -xf "$DL"/rq-study-work.tar.zst -C data
unzip "$DL"/rq-study-scripts-results.zip -d data
docker compose up -d postgres
zstd -dc "$DL"/esphea-db.sql.zst |
  docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U esphea -d esphea
make up
```

Restore the dump into a fresh `pgdata` volume, before `make up` runs the migrations; the dump
already carries the Alembic revision, so they have nothing left to do. To reuse the
data without the platform, read the CSV files of `db-tables.zip` and the Parquet snapshots
directly. `rq-study/README.md` explains how to rerun each analysis script and which paper uses
which result.

## What was left out

Only what the database references was packed: the current attempt of every completed run and
analysis. {{EXCLUDED}}
