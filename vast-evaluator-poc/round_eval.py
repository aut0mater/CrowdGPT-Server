#!/usr/bin/env python3
"""Score the published merged checkpoint on ng-eval-v1; emit coordinator-shaped JSON.

Pins the Hugging Face revision (resolving ``main`` to its commit sha when no
``--revision`` is given), downloads the bf16 weights itself (``reproduce_eval``
hardcodes ``revision="main"``), hashes them, and records provenance. Emits the
keys ``_round_eval`` on the coordinator consumes (``loss``, ``ciLow``, ``ciHigh``,
``windows``, ``manifestSha256``, ``modelSha256``, ``source``) plus provenance.

    python round_eval.py --client-repo /root/CrowdGPT --count 64 --out /root/round_eval.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def _get_json(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def _download(url: str, dest: Path) -> str:
    """Stream ``url`` to ``dest``; return sha256 hex digest."""
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=300) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            f.write(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--client-repo", default="/root/CrowdGPT")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--weights-dir", default="/root/weights")
    ap.add_argument("--out", default="/root/round_eval.json")
    ap.add_argument("--self-check", action=argparse.BooleanOptionalAction, default=True,
                    help="run the uniform-logits harness self-check first (default: on)")
    args = ap.parse_args(argv)

    total_t0 = time.perf_counter()
    client_repo = Path(args.client_repo)
    sys.path.insert(0, str(client_repo / "tools"))
    sys.path.insert(0, str(client_repo))
    import reproduce_eval  # noqa: E402
    from crowdgpt_ng.eval import EvalError  # noqa: E402
    from crowdgpt_ng.loss_gate import load_client_module  # noqa: E402

    repo = args.repo or load_client_module(client_repo).HF_MODEL_REPO_ID

    revision = args.revision
    if revision is None:
        try:
            body = _get_json(f"https://huggingface.co/api/models/{repo}")
            revision = body.get("sha")
        except Exception:
            revision = None
        if not revision:
            print(f"error: cannot resolve {repo} main revision", file=sys.stderr)
            return 2

    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    download_t0 = time.perf_counter()
    digests: dict[str, str] = {}
    try:
        for fn in ("model_bf16.safetensors", "engram_bf16.safetensors"):
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{fn}"
            digests[fn] = _download(url, weights_dir / fn)
    except (urllib.error.HTTPError, urllib.error.URLError) as exc:
        print(f"error: cannot fetch {fn} at {revision}: {exc.reason if hasattr(exc, 'reason') else exc}",
              file=sys.stderr)
        return 2
    download_s = time.perf_counter() - download_t0

    global_step = None
    try:
        ts = _get_json(f"https://huggingface.co/{repo}/resolve/{revision}/training_state.json")
        if ts.get("globalStep") is not None:
            global_step = int(ts["globalStep"])
    except Exception:
        global_step = None

    proc = subprocess.run(["git", "-C", str(client_repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    client_commit = proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "unknown"

    manifest_path = client_repo / "eval/ng-eval-v1/manifest.json"
    self_check = None
    try:
        if args.self_check:
            sc = reproduce_eval.run(manifest_path, model="uniform", count=4, seed=0,
                                    data_root=client_repo, device=None, weights=None, engram=None)
            self_check = {"loss": sc["loss"], "expectedLoss": sc.get("expectedLoss"),
                          "matchesExpected": bool(sc.get("matchesExpected"))}

        score_t0 = time.perf_counter()
        report = reproduce_eval.run(
            manifest_path, model="client", count=args.count, seed=args.seed,
            data_root=client_repo, device=args.device,
            weights=str(weights_dir / "model_bf16.safetensors"),
            engram=str(weights_dir / "engram_bf16.safetensors"))
        score_s = time.perf_counter() - score_t0
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        gpu = "cpu"

    windows = int(report["windows"])
    result = {
        "source": "vast_round_eval",
        "repo": repo,
        "revision": revision,
        "globalStep": global_step,
        "modelSha256": digests["model_bf16.safetensors"],
        "engramSha256": digests["engram_bf16.safetensors"],
        "clientCommit": client_commit,
        "manifestName": report["manifest_name"],
        "manifestSha256": report["manifest_sha256"],
        "modelId": report["model_id"],
        "windows": windows,
        "tokens": int(report["tokens"]),
        "seed": int(report["seed"]),
        "loss": report["loss"],
        "ciLow": report["ci_low"],
        "ciHigh": report["ci_high"],
        "gpu": gpu,
        "seconds": {"download": round(download_s, 3), "score": round(score_s, 3),
                    "total": round(time.perf_counter() - total_t0, 3)},
        "secPerWindow": round(score_s / windows, 3) if windows else 0.0,
        "selfCheck": self_check,
    }
    text = json.dumps(result, indent=2)
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
