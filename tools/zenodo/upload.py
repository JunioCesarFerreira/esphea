#!/usr/bin/env python3
"""Upload the bundle built by build_bundle.py to a Zenodo draft. It never publishes.

The first call creates a draft with the metadata of ``metadata.json`` and a reserved DOI,
and records the draft in ``<bundle>/.deposition.json``; later calls resume it. Files that
are already in the draft with the same size and MD5 are skipped, so an interrupted upload
can simply be restarted. Review the draft and publish it on the Zenodo web page.

The personal access token (scopes ``deposit:write`` and ``deposit:actions``) is read from
the ``ZENODO_TOKEN`` environment variable. Test first with ``--sandbox``, which uses
https://sandbox.zenodo.org and needs a token created there.

Usage:
    ZENODO_TOKEN=... python3 tools/zenodo/upload.py [--bundle DIR] [--sandbox]
                                                    [--deposition ID] [--update-metadata]
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote, urlsplit

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HOSTS = {False: "https://zenodo.org", True: "https://sandbox.zenodo.org"}
STATE = ".deposition.json"
MAX_FILES, MAX_BYTES = 100, 50 * 10**9
CHUNK = 8 << 20


def api(method: str, url: str, token: str, payload: dict | None = None) -> dict:
    request = urllib.request.Request(
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        method=method,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                 "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        sys.exit(f"{method} {url}: HTTP {error.code}\n{error.read().decode(errors='replace')}")
    return json.loads(body) if body else {}


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def put_file(bucket: str, path: Path, token: str) -> None:
    """Stream ``path`` into the draft's bucket and check the MD5 that Zenodo reports."""
    url = urlsplit(bucket)
    size = path.stat().st_size
    digest = hashlib.md5()
    conn = http.client.HTTPSConnection(url.netloc, timeout=600)
    conn.putrequest("PUT", f"{url.path}/{quote(path.name)}")
    conn.putheader("Authorization", f"Bearer {token}")
    conn.putheader("Content-Type", "application/octet-stream")
    conn.putheader("Content-Length", str(size))
    conn.endheaders()
    sent, start = 0, time.monotonic()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            conn.send(chunk)
            digest.update(chunk)
            sent += len(chunk)
            rate = sent / max(time.monotonic() - start, 1e-9) / 2**20
            print(f"\r  {path.name}: {100 * sent / size:5.1f}% ({rate:.1f} MB/s)",
                  end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    response = conn.getresponse()
    body = response.read().decode(errors="replace")
    if response.status >= 300:
        sys.exit(f"PUT {path.name}: HTTP {response.status}\n{body}")
    remote = json.loads(body).get("checksum", "").removeprefix("md5:")
    if remote != digest.hexdigest():
        sys.exit(f"{path.name}: Zenodo reports MD5 {remote}, local MD5 is {digest.hexdigest()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bundle", type=Path, default=REPO / "dist" / "zenodo")
    parser.add_argument("--sandbox", action="store_true", help="use sandbox.zenodo.org")
    parser.add_argument("--deposition", type=int, help="resume this draft instead")
    parser.add_argument("--update-metadata", action="store_true",
                        help="overwrite the draft's metadata with metadata.json")
    args = parser.parse_args()

    token = os.environ.get("ZENODO_TOKEN") or sys.exit("set ZENODO_TOKEN")
    host = HOSTS[args.sandbox]
    bundle: Path = args.bundle.resolve()
    files = sorted(f for f in bundle.iterdir() if f.is_file() and not f.name.startswith("."))
    if "SHA256SUMS" not in {f.name for f in files}:
        sys.exit(f"{bundle} has no SHA256SUMS; build the bundle first")
    if len(files) > MAX_FILES or sum(f.stat().st_size for f in files) > MAX_BYTES:
        sys.exit(f"Zenodo accepts at most {MAX_FILES} files and {MAX_BYTES / 1e9:.0f} GB")
    metadata = json.loads((HERE / "metadata.json").read_text())

    state_file = bundle / STATE
    deposition_id = args.deposition
    if deposition_id is None and state_file.exists():
        state = json.loads(state_file.read_text())
        if state["host"] != host:
            sys.exit(f"{state_file} belongs to {state['host']}; pass --deposition or remove it")
        deposition_id = state["id"]

    base = f"{host}/api/deposit/depositions"
    if deposition_id is None:
        deposition = api("POST", base, token, {"metadata": {**metadata, "prereserve_doi": True}})
        print(f"Created draft {deposition['id']}", file=sys.stderr)
    else:
        deposition = api("GET", f"{base}/{deposition_id}", token)
        if deposition.get("submitted"):
            sys.exit(f"deposition {deposition_id} is already published; create a new version")
        if args.update_metadata:
            keep = {"prereserve_doi": deposition["metadata"].get("prereserve_doi", True)}
            deposition = api("PUT", f"{base}/{deposition_id}", token,
                             {"metadata": {**metadata, **keep}})
        print(f"Resuming draft {deposition['id']}", file=sys.stderr)
    state_file.write_text(json.dumps({"host": host, "id": deposition["id"]}) + "\n")

    remote = {f["filename"]: f for f in deposition.get("files", [])}
    for path in files:
        known = remote.get(path.name)
        if known and int(known["filesize"]) == path.stat().st_size \
                and known["checksum"].removeprefix("md5:") == md5_of(path):
            print(f"  {path.name}: already uploaded", file=sys.stderr)
            continue
        put_file(deposition["links"]["bucket"], path, token)

    doi = deposition["metadata"].get("prereserve_doi", {}).get("doi", "(none)")
    print(f"\nReserved DOI: {doi}\nDraft: {deposition['links']['html']}\n"
          "Review the metadata and files there, then publish.")


if __name__ == "__main__":
    main()
