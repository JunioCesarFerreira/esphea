# Zenodo deposit of the experimental data

These tools publish the contents of `data/` and of the platform database as a Zenodo dataset.

| File | Role |
|---|---|
| [`stage_platform.py`](stage_platform.py) | Merges a backup of the platform (database dump and `data/runs`) with the live platform into a throw-away database container and `dist/zenodo-stage/`, without touching the live platform. |
| [`build_bundle.py`](build_bundle.py) | Packs the platform (live or staged), `data/rq-study` and the protocol of campaign 4 into `dist/zenodo/`: a few archives, a README, an inventory and checksums. |
| [`DATASET_README.md`](DATASET_README.md) | Template of the deposit's `README.md` (layout, snapshot format, how to restore). |
| [`metadata.json`](metadata.json) | Zenodo metadata of the record (title, creators, description, license, related identifiers). |
| [`upload.py`](upload.py) | Uploads the bundle to a Zenodo draft with a reserved DOI. It never publishes. |

The scripts need only Python 3.11+, `tar`, `zstd`, `sha256sum` and Docker.

## Bundle layout

The archives keep their members relative to `data/`, so extracting all of them into one
directory restores it.

- `esphea-db.sql.zst` and `db-tables.zip`: database dump, and the four tables as CSV.
- `runs-study.tar`, `runs-replication.tar`, `runs-dtlz2h.tar`, `runs-morphism-dtlz2.tar`,
  `runs-demo.tar`: the platform runs, grouped by experiment name and creation time (`RUN_GROUPS`
  in `build_bundle.py`).
- `platform-analyses.tar`: outputs of the completed platform analyses.
- `rq-study-c3-runs.tar` and `rq-study-c4-runs.tar`: campaigns 3 and 4, which ran outside the
  database.
- `rq-study-work.tar.zst`: the rest of `rq-study/work/`.
- `rq-study-scripts-results.zip`: the study scripts, aggregated results and figures, and the
  protocol of campaign 4 (`--protocol`, by default from the sibling `ESPHEA-Overleaf` checkout).

Only what the database references is packed: the current attempt of every completed run and
analysis. Directories of deleted runs and superseded attempts are left out and counted in
`inventory.json`.

## Steps

1. **Freeze the code.** Commit and push. The bundle records `git rev-parse HEAD` and warns
   about uncommitted changes. Ideally create a GitHub release and let the GitHub–Zenodo
   integration archive it, so the code gets its own DOI. Then add that DOI to
   `related_identifiers` in `metadata.json` (`"relation": "isSupplementTo"`).
2. **Review the metadata.** Edit `metadata.json`: title, description, version, and optionally
   `affiliation` and `orcid` of each creator. Also refresh `data/rq-study/README.md`, which is
   shipped as is.
3. **Stage the platform.** The platform was reset on 2026-11-29 after a backup; the runs of
   campaigns 1 and 2 are only in that backup. With the platform running (`make up`), merge it
   with the live state:
   ```sh
   make zenodo-stage ARGS="--backup ~/Documentos/esphea-db-backup-2026-11-29"
   ```
   Wait until no analysis is running on the live platform first: a running analysis is staged
   as not completed and left out.
4. **Build.**
   ```sh
   STAGE="--platform-data dist/zenodo-stage/data --pg-container esphea-zenodo-pg"
   make zenodo-bundle ARGS="--dry-run $STAGE"   # what goes where, and sizes
   make zenodo-bundle ARGS="$STAGE"             # about 32 GB in dist/zenodo/
   make zenodo-stage ARGS=--clean               # drop the container and the stage
   ```
   Without the stage arguments the bundle packs the live platform only.
5. **Rehearse on the sandbox.** Create a token at <https://sandbox.zenodo.org> (Applications →
   Personal access tokens, scopes `deposit:write` and `deposit:actions`):
   ```sh
   ZENODO_TOKEN=... make zenodo-upload ARGS=--sandbox
   ```
   Open the printed draft and check the record page and a download. Then delete
   `dist/zenodo/.deposition.json`, which points at the sandbox draft.
6. **Upload.** Use a token from <https://zenodo.org>:
   ```sh
   ZENODO_TOKEN=... make zenodo-upload
   ```
   The draft gets a reserved DOI. If the upload is interrupted, run the same command again:
   it resumes the draft and skips the files that are already there. After editing
   `metadata.json`, pass `ARGS=--update-metadata`.
7. **Publish.** Review the draft on the web page and publish it. Published files cannot be
   changed: later data go into a *new version* of the record, which keeps a concept DOI for all
   versions.
8. **Cite.** Put the DOI in the papers, in `CITATION.cff` (`identifiers`) and in the main README.

Keep the token out of shell history, for example with `read -s ZENODO_TOKEN; export ZENODO_TOKEN`.
