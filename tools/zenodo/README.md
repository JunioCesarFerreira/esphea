# Zenodo deposit of the experimental data

These tools publish the contents of `data/` and of the platform database as a Zenodo dataset.

| File | Role |
|---|---|
| [`build_bundle.py`](build_bundle.py) | Packs `data/` and the database into `dist/zenodo/`: a few archives, a README, an inventory and checksums. |
| [`DATASET_README.md`](DATASET_README.md) | Template of the deposit's `README.md` (layout, snapshot format, how to restore). |
| [`metadata.json`](metadata.json) | Zenodo metadata of the record (title, creators, description, license, related identifiers). |
| [`upload.py`](upload.py) | Uploads the bundle to a Zenodo draft with a reserved DOI. It never publishes. |

The scripts need only Python 3.11+, `tar`, `zstd`, `sha256sum` and Docker.

## Bundle layout

The archives keep their members relative to `data/`, so extracting all of them into one
directory restores it.

- `esphea-db.sql.zst` and `db-tables.zip`: database dump, and the four tables as CSV.
- `runs-study.tar`, `runs-replication.tar`, `runs-dtlz2h.tar`, `runs-demo.tar`: the platform runs,
  grouped by experiment name (`RUN_GROUPS` in `build_bundle.py`).
- `platform-analyses.tar`: outputs of the completed platform analyses.
- `rq-study-c3-runs.tar`: campaign 3, which runs outside the database.
- `rq-study-work.tar.zst`: the rest of `rq-study/work/`.
- `rq-study-scripts-results.zip`: the study scripts, aggregated results and figures.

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
3. **Build.** With the platform running (`make up`):
   ```sh
   make zenodo-bundle ARGS=--dry-run    # what goes where, and sizes
   make zenodo-bundle                   # about 16 GB in dist/zenodo/
   ```
4. **Rehearse on the sandbox.** Create a token at <https://sandbox.zenodo.org> (Applications →
   Personal access tokens, scopes `deposit:write` and `deposit:actions`):
   ```sh
   ZENODO_TOKEN=... make zenodo-upload ARGS=--sandbox
   ```
   Open the printed draft and check the record page and a download. Then delete
   `dist/zenodo/.deposition.json`, which points at the sandbox draft.
5. **Upload.** Use a token from <https://zenodo.org>:
   ```sh
   ZENODO_TOKEN=... make zenodo-upload
   ```
   The draft gets a reserved DOI. If the upload is interrupted, run the same command again:
   it resumes the draft and skips the files that are already there. After editing
   `metadata.json`, pass `ARGS=--update-metadata`.
6. **Publish.** Review the draft on the web page and publish it. Published files cannot be
   changed: later data go into a *new version* of the record, which keeps a concept DOI for all
   versions.
7. **Cite.** Put the DOI in the papers, in `CITATION.cff` (`identifiers`) and in the main README.

Keep the token out of shell history, for example with `read -s ZENODO_TOKEN; export ZENODO_TOKEN`.
