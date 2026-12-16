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
import concurrent.futures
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


def _score_gpu_nll(client_repo: Path, manifest_path: Path, weights_dir: Path,
                   count: int, seed: int, device: str | None) -> dict:
    """Score with the NLL computed on-device in float32 (experimental).

    Same windows, same bootstrap CI, same report shape as
    `reproduce_eval.run(model="client")`; only the loss reduction differs:
    torch cross-entropy on the forward-pass device instead of a float64
    numpy cast + logsumexp on CPU. Numerics differ at float32-vs-float64
    rounding level — opt-in via --gpu-nll, off by default.
    """
    import torch
    import torch.nn.functional as F

    from crowdgpt_ng.eval import (EvalReport, bootstrap_ci, decimal_str,
                                  load_manifest, read_window, sample_windows,
                                  verify_shards)
    from crowdgpt_ng.loss_gate import load_client_module

    client = load_client_module(client_repo)
    manifest = load_manifest(manifest_path)
    paths = verify_shards(manifest, root=client_repo)
    chosen = sample_windows(manifest, count, seed=seed)

    iw = client._load_safetensors_flat(
        str(weights_dir / "model_bf16.safetensors"), client.EXPECTED_MODEL_SIZE, "model weights")
    ie = None
    if getattr(client, "ENGRAM_ACTIVE", False):
        ie = client._load_safetensors_flat(
            str(weights_dir / "engram_bf16.safetensors"), client.EXPECTED_ENGRAM_SIZE, "engram weights")
    dev, backend = client.detect_training_backend(device)
    model = client._build_model(backend, dev, iw, ie, lambda *a, **k: None,
                                bs=1, sl=manifest.seq_len)
    model.eval()
    version = getattr(client, "CLIENT_VERSION", "unknown")

    totals: list[float] = []
    tokens = 0
    with torch.no_grad():
        for window in chosen:
            shard = manifest.shards[window.shard]
            sequence = read_window(paths[window.shard], window.offset,
                                   manifest.seq_len + 1, shard.dtype)
            inputs = torch.as_tensor(sequence[:-1], dtype=torch.int64,
                                     device=dev).unsqueeze(0)
            targets = torch.as_tensor(sequence[1:], dtype=torch.int64, device=dev)
            logits = model(inputs)[0].float()
            loss = F.cross_entropy(logits, targets, reduction="mean")
            totals.append(float(loss.item()))
            tokens += int(targets.numel())

    low, high = bootstrap_ci(totals, seed=seed, iterations=1000)
    mean = sum(totals) / len(totals)
    report = EvalReport(
        manifest_name=manifest.name,
        manifest_sha256=manifest.sha256(),
        model_id=f"crowdgpt-client-{version}",
        windows=len(totals),
        tokens=tokens,
        loss=decimal_str(mean),
        ci_low=decimal_str(low),
        ci_high=decimal_str(high),
        seed=seed,
        code_commit="unknown",
    )
    return report.to_dict()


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
    ap.add_argument("--gpu-nll", action="store_true",
                    help="experimental: compute per-token NLL on-device in float32 "
                         "instead of reproduce_eval's float64 CPU path (off by default)")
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

    # Hash-verified revision cache: a worker that already holds this exact
    # revision re-hashes the files (seconds) instead of re-downloading 2.3 GB
    # (minutes). Digest equality is the proof, so a stale/partial file still
    # triggers a download.
    sidecar_path = weights_dir / "provenance.json"
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except Exception:
        sidecar = {}
    cached = sidecar.get(revision, {}) if isinstance(sidecar, dict) else {}
    if not isinstance(cached, dict): cached = {}  # malformed sidecar: treat as cache miss

    def _sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def _fetch(fn: str) -> tuple[str, str, bool]:
        """Return (fn, sha256, reused). Raises HTTPError/URLError on failure."""
        dest = weights_dir / fn
        want = cached.get(fn)
        if want and dest.exists() and _sha256_file(dest) == want:
            return fn, want, True
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{fn}"
        return fn, _download(url, dest), False

    # Both weight files download concurrently: wall time is max(), not sum().
    digests: dict[str, str] = {}
    reused_all = True
    print(f"stage: weights for {repo}@{revision[:12]} -> {weights_dir} (cache-check/download)", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(_fetch, fn): fn
                   for fn in ("model_bf16.safetensors", "engram_bf16.safetensors")}
        try:
            for fut in concurrent.futures.as_completed(futures):
                fn, digest, reused = fut.result()
                digests[fn] = digest
                reused_all = reused_all and reused
        except (urllib.error.HTTPError, urllib.error.URLError) as exc:
            failed = next((f for f in futures if f.done() and f.exception() is not None), None)
            fn = futures[failed] if failed is not None else "model_bf16.safetensors"
            print(f"error: cannot fetch {fn} at {revision}: "
                  f"{exc.reason if hasattr(exc, 'reason') else exc}", file=sys.stderr)
            return 2
    download_s = time.perf_counter() - download_t0
    print(f"stage: weights ready in {download_s:.1f}s (reused_all={reused_all})", flush=True)
    if reused_all:
        print(f"note: weights reused from hash-verified cache at {revision}", file=sys.stderr)

    global_step = None
    try:
        ts = _get_json(f"https://huggingface.co/{repo}/resolve/{revision}/training_state.json")
        if ts.get("globalStep") is not None:
            global_step = int(ts["globalStep"])
    except Exception:
        global_step = None

    try:
        entry = dict(digests)
        if global_step is not None:
            entry["globalStep"] = global_step
        sidecar = dict(sidecar) if isinstance(sidecar, dict) else {}
        sidecar[revision] = entry
        sidecar_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass  # cache is an optimization; never fatal

    proc = subprocess.run(["git", "-C", str(client_repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    client_commit = proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "unknown"

    manifest_path = client_repo / "eval/ng-eval-v1/manifest.json"
    self_check = None
    try:
        if args.self_check:
            print("stage: harness self-check (uniform, 4 windows)...", flush=True)
            sc = reproduce_eval.run(manifest_path, model="uniform", count=4, seed=0,
                                    data_root=client_repo, device=None, weights=None, engram=None)
            self_check = {"loss": sc["loss"], "expectedLoss": sc.get("expectedLoss"),
                          "matchesExpected": bool(sc.get("matchesExpected"))}
            print(f"stage: self-check loss={sc['loss']} matchesExpected={self_check['matchesExpected']}", flush=True)

        print(f"stage: scoring count={args.count} seed={args.seed} gpu_nll={args.gpu_nll} "
              f"device={args.device or 'auto'}...", flush=True)
        score_t0 = time.perf_counter()
        if args.gpu_nll:
            report = _score_gpu_nll(client_repo, manifest_path, weights_dir,
                                    args.count, args.seed, args.device)
        else:
            report = reproduce_eval.run(
                manifest_path, model="client", count=args.count, seed=args.seed,
                data_root=client_repo, device=args.device,
                weights=str(weights_dir / "model_bf16.safetensors"),
                engram=str(weights_dir / "engram_bf16.safetensors"))
        score_s = time.perf_counter() - score_t0
        print(f"stage: scoring done in {score_s:.1f}s loss={report['loss']} "
              f"windows={report['windows']}", flush=True)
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
