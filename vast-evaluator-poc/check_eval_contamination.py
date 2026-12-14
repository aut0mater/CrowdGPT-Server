#!/usr/bin/env python3
"""Check that ng-eval-v1 source files are still present (and same size) in Pending.

``eval/ng-eval-v1/sources.json`` lists 42 files (path/bytes/tokens/shard, no
per-file sha256) drawn from ``Vxtzq/CrowdGPT-Pending`` at a pinned revision.
This check HEADs each path at the dataset's current ``main`` (or ``--revision``)
and classifies it present / size_changed / missing / error.

Honest limit: presence in Pending does not prove non-merge and byte identity
cannot be checked because sources.json records no per-file sha256.

    python check_eval_contamination.py --client-repo D:/development/CrowdGPT
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from pathlib import Path

LIMIT = ("Limit: presence in Pending does not prove non-merge and byte identity "
         "cannot be checked because sources.json records no per-file sha256.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--client-repo", default="/root/CrowdGPT")
    ap.add_argument("--dataset", default="Vxtzq/CrowdGPT-Pending")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--json", action="store_true", help="emit raw JSON instead of text rows")
    args = ap.parse_args(argv)

    import requests

    sources = json.loads((Path(args.client_repo) / "eval/ng-eval-v1/sources.json")
                         .read_text(encoding="utf-8"))
    entries = sources["files"]

    dataset_sha = None
    try:
        r = requests.get(f"https://huggingface.co/api/datasets/{args.dataset}", timeout=30)
        if r.status_code == 200:
            dataset_sha = r.json().get("sha")
    except Exception:
        dataset_sha = None

    rows = []
    for entry in entries:
        path, expected = entry["path"], int(entry["bytes"])
        quoted = urllib.parse.quote(path, safe="")
        url = f"https://huggingface.co/datasets/{args.dataset}/resolve/{args.revision}/{quoted}"
        status, length = None, None
        try:
            resp = requests.head(url, allow_redirects=True, timeout=30)
            status = resp.status_code
            raw_len = resp.headers.get("Content-Length")
            length = int(raw_len) if raw_len is not None else None
        except Exception as exc:  # noqa: BLE001 - classified as error row
            rows.append({"path": path, "bytes": expected, "status": "error",
                         "http": None, "contentLength": None, "detail": str(exc)})
            continue
        if status == 200 and length == expected:
            cls = "present"
        elif status == 200:
            cls = "size_changed"
        elif status == 404:
            cls = "missing"
        else:
            cls = "error"
        rows.append({"path": path, "bytes": expected, "status": cls,
                     "http": status, "contentLength": length})

    counts = {k: sum(1 for r in rows if r["status"] == k)
              for k in ("present", "size_changed", "missing", "error")}
    ok = counts["present"] == len(rows)
    verdict = (f"verdict: {counts['present']}/{len(rows)} present, "
               f"{counts['size_changed']} size_changed, {counts['missing']} missing, "
               f"{counts['error']} error — " + ("all present and size-unchanged" if ok else "NOT clean"))

    if args.json:
        print(json.dumps({"dataset": args.dataset, "revision": args.revision,
                          "datasetSha": dataset_sha, "counts": counts,
                          "verdict": verdict, "limit": LIMIT, "rows": rows}, indent=2))
    else:
        print(f"dataset: {args.dataset} sha={dataset_sha} revision={args.revision}")
        for r in rows:
            print(f"{r['status']:<13} bytes={r['bytes']:<8} http={r['http']} "
                  f"len={r['contentLength']} {r['path']}")
        print(f"summary: {len(rows)} files, " +
              ", ".join(f"{k}={v}" for k, v in counts.items()))
        print(verdict)
        print(LIMIT)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
