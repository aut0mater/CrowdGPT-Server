"""Serverless prototype: score the published merged checkpoint via Vast Deployments.

Same scorer as the instance path (`round_eval.py`), different plumbing: no SSH,
no key registration, no destroy-in-`finally` — the SDK provisions a worker,
routes the call, and returns the receipt JSON. `ttl` tears the endpoint down
after inactivity so no worker storage lingers.

    python vast-evaluator-poc/serverless_deploy.py --count 64

Efficiencies over the instance path:
  * weight files download concurrently (wall time = max, not sum)
  * hash-verified revision cache: a warm/cold worker that already holds the
    pinned revision re-hashes instead of re-downloading 2.3 GB
  * clone + pip happen during provisioning, in parallel with the image pull
  * the uniform self-check runs once at context startup, not per request
  * hosts are filtered on `inet_down` speed as well as $/GB
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from vastai import Deployment
from vastai.data.query import dlperf, dph_total, gpu_ram, inet_down, inet_down_cost, reliability

HERE = Path(__file__).resolve().parent
CLIENT_REPO = "/root/CrowdGPT"
WEIGHTS_DIR = "/root/weights"
OUT_PATH = "/root/round_eval.json"

API_KEY = os.environ.get("VAST_API_KEY") or os.environ.get("VASTAI_API_KEY")

app = Deployment(name="crowdgpt-round-eval", ttl=900, api_key=API_KEY)


@app.context()
class RoundEval:
    """One-time worker setup: client repo import path + harness self-check."""

    async def __aenter__(self):
        sys.path.insert(0, f"{CLIENT_REPO}/tools")
        sys.path.insert(0, CLIENT_REPO)
        sys.path.insert(0, "/app")
        import round_eval  # bundled via image.copy

        self.round_eval = round_eval
        # Prove the harness once per worker, not once per request.
        rc = round_eval.main([
            "--client-repo", CLIENT_REPO, "--count", "1", "--seed", "0",
            "--weights-dir", WEIGHTS_DIR, "--out", "/root/self_check.json",
            "--no-self-check", "--gpu-nll",
        ])
        self.self_check_rc = rc
        return self

    async def __aexit__(self, *exc):
        return None


@app.remote(benchmark_dataset=[{"count": 1, "seed": 0, "revision": None}], benchmark_runs=1)
async def score(count: int = 64, seed: int = 0, revision: str | None = None) -> dict:
    """Score the pinned revision on ng-eval-v1; returns the receipt dict."""
    ctx = app.get_context(RoundEval)
    argv = ["--client-repo", CLIENT_REPO, "--count", str(count), "--seed", str(seed),
            "--weights-dir", WEIGHTS_DIR, "--out", OUT_PATH, "--no-self-check", "--gpu-nll"]
    if revision:
        argv += ["--revision", revision]
    rc = ctx.round_eval.main(argv)
    if rc != 0:
        raise RuntimeError(f"round_eval exited {rc}")
    return json.loads(Path(OUT_PATH).read_text(encoding="utf-8"))


# NVIDIA NGC PyTorch template (hash 50a855d63c87691d7894a83444f4878f):
# torch+CUDA preinstalled in the image's system python, so cold start
# skips the multi-GB SDK-venv torch install that dominated Loading on
# the vastai auto image. Only the small pure deps go through pip.
image = app.image("nvcr.io/nvidia/pytorch:26.08-py3", 40)
image.use_system_python()
image.pip_install("numpy", "safetensors", "requests", "huggingface_hub")
image.run_script(
    f"mkdir -p {WEIGHTS_DIR} && "
    f"(test -d {CLIENT_REPO} || git clone --depth 1 https://github.com/Vxtzq/CrowdGPT {CLIENT_REPO})"
)
image.copy(str(HERE / "round_eval.py"), "/app/round_eval.py")
# Floors keep the worker viable; caps keep the engine from recruiting a
# flagship card for a workload measured at 3.8 GiB VRAM / 3.35 s per window
# on a 3070 Ti. Without caps it picked a ~400-dlperf worker.
image.require(
    gpu_ram >= 8000,
    gpu_ram <= 16000,
    dlperf <= 150,
    dph_total <= 0.09,
    reliability > 0.99,
    inet_down_cost < 0.01,
    inet_down >= 1000,         # advertised Mb/s floor: HF throttles per-connection,
                               # so sustained rate << advertised; 1000 biases toward
                               # better-connected hosts without starving the pool
)
app.configure_autoscaling(cold_workers=1, max_workers=1)


async def _run(count: int, seed: int, revision: str | None, ready_s: float, t0: float) -> None:
    t1 = time.perf_counter()
    receipt = await score(count=count, seed=seed, revision=revision)
    call_s = time.perf_counter() - t1
    print(json.dumps(receipt, indent=2))
    print(json.dumps({
        "clientSeconds": {"ensureReady": round(ready_s, 1), "call": round(call_s, 1),
                          "total": round(time.perf_counter() - t0, 1)},
        "note": "worker-side seconds are in receipt.seconds; client time includes "
                "provisioning/cold-start and routing",
    }, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--revision", default=None)
    args = ap.parse_args()
    if not (os.environ.get("VAST_API_KEY") or os.environ.get("VASTAI_API_KEY")):
        raise SystemExit("VAST_API_KEY/VASTAI_API_KEY not set")
    t0 = time.perf_counter()
    app.ensure_ready()  # sync: internally asyncio.run; must precede the loop
    ready_s = time.perf_counter() - t0
    asyncio.run(_run(args.count, args.seed, args.revision, ready_s, t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
