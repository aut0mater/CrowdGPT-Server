# Vast evaluator PoC — findings (draft for PR/issue comment)

Status: local steps done; **live lifecycle test passed 2026-12-13**, and the
**SSH result-retrieval hop + a real-data perf run are proven** (see "SSH
retrieval" and "Real-data perf" below). Production hardening (canary
probes, spot re-verification, published image) remains design-stage.

## Live receipt (2026-12-13)

```
chosen offer id=64823095 RTX 4060 Ti arch=nvidia dph_total=$0.0548 down=$0.0026/GB loc=South Korea, KR
created instance 65723083
running after 195s: ssh ssh4.vast.ai:22326 status=running
evaluator self-test ran in-instance; result at /root/poc_result.json
destroyed instance 65723083
elapsed_s=210.6 approx_compute_cost_usd=0.0032 (excludes bandwidth/storage)
```

- Key delivered via 1Password Environments (`op run --environment …`,
  op 2.43.0 local binary in `/.op-local/` — the system CLI 2.32.1 lacks the
  `--environment` flag; value never printed).
- Bid (interruptible) 4060 Ti, 16 GB, at $0.0548/hr all-in at selection.
  Boot-to-running 195 s (image pull dominates; warm sessions in production
  would reuse a cached image/volume). Total billed compute ≈ $0.003.
- Honest limit: the in-instance self-test result file was **not retrieved**
  in that run — proving the evaluator executed was out of scope for the
  lifecycle PoC (destroy-in-finally). Retrieval was proven separately
  (next section).

## SSH retrieval (2026-12-13, second live run)

The API exposes **no SSH password field** on instances, and an account with
no registered keys cannot SSH in at all (probe run: RTX 3080 Ti instance
65723781, cleanly destroyed, SSH auth failed). The working route is
account-level keys: `POST /api/v0/ssh` with a public key applies to new
instances. The driver now supports this end-to-end (`--perf` registers
`vast-evaluator-poc/ssh_poc_key.pub` first; the matching private key stays local and
gitignored) and retrieves in-instance result files over SSH. Serverless
sessions remain an alternative hop for production.

## Real-data perf run (2026-12-13, RTX A4000 instance 65724471)

`vast-evaluator-poc/perf_test.py` ran **in-instance** against production code: published
Crowd-v1 bf16 weights from HF (`model_bf16.safetensors` +
`engram_bf16.safetensors`, about 2 GB) and 16 `ng-eval-v1` held-out windows
(seq_len 2048) via `crowdgpt_ng.loss_gate.client_logits_from_arrays` +
`crowdgpt_ng.eval.evaluate`, then a candidate = base + seeded Gaussian
noise (σ=1e-3; a throughput stand-in with real shapes/forward passes):

```json
{
  "gpu": "NVIDIA RTX A4000",
  "windows": 16,
  "seq_len": 2048,
  "load_s": 0.12,
  "build_s": 18.35,
  "base_score_s": 80.51,
  "base_loss": "4.773556",
  "cand_score_s": 61.98,
  "cand_loss": "4.788864",
  "sec_per_window": 4.453,
  "windows_per_sec": 0.22,
  "est_s_for_50_clients_x8win": 1781.2
}
```

Reading: **about 4.5 s per window** at batch size 1 on a mid-grade card
(base pass carries warmup; candidate pass ran faster, so treat ±25%).
An hourly batch of 25 deltas × 8 windows/objective ≈ 200 windows ≈
15 min of scoring + about 18 s model build — about $0.02/session compute at
about $0.07/hr, consistent with the about $14/mo estimate below. The noise
candidate's loss moved +0.0153, i.e. the pipeline does measure candidate
weights end-to-end (it is not echoing the base).

Two bugs found and fixed by this run (both in the PoC harness, not
production code): the stock PyTorch image lacks the `safetensors`
package (driver `onstart` now `pip install`s it), and `perf_test.py`
passed `bootstrap_iterations=0`, which `evaluate()` rejects (now 100).
The first driver job was cancelled manually after the `safetensors`
crash left it polling for a result that would never arrive; the instance
was then destroyed explicitly via the API (65724471) — a reminder that
cancelling the driver bypasses its destroy-in-`finally` discipline.

## What was built (`vast-evaluator-poc/`)

- `vast_search.py` — unauthenticated live offer search against
  `POST https://console.vast.ai/api/v0/bundles/`, vendor-agnostic
  (no `gpu_name` filter; `gpu_ram`, reliability, bandwidth-cost filters).
- `vast_driver.py` — lifecycle driver: search → create (`PUT /asks/{id}/`)
  → poll `actual_status` → destroy in a `finally` (no rent-and-strand path).
  Dry-run by default; `--live` requires a scoped API key.
- `evaluator_server.py` — `POST /score/batch`: downloads each delta from a
  presigned-style URL, verifies SHA-256, returns per-window losses.
  `--fixture` mode is a deterministic stand-in scorer for plumbing tests;
  real mode wires `tools/eval_local.py`.
- `test_poc_local.py` — local end-to-end plumbing test (delta file server
  standing in for R2/B2 presigned GETs).

Local test result (run 2026-12-13):

```
mode: fixture
good:    mean_delta=-0.0200 margin=0.0001 accepted=True
poison:  mean_delta=+0.5000 margin=0.0001 accepted=False
corrupt: rejected pre-scoring (sha256_mismatch)
PASS
```

Verdicts use the production rule (`solo_check.judge_paired`), so the
coordinator-side half of the design is exercised against real code.

## Live market snapshot (unauthenticated search, same day)

Selection policy matters more than headline GPU rates:

- Cheapest viable picks at query time: RTX A4000 (16 GB) at
  $0.0575/hr interruptible / $0.0668/hr on-demand, bandwidth $0.004/GB,
  Japan — found by cheapest-`dph_total` subject to a 3060-class perf floor.
  Sorting purely by `dlperf_per_dphtotal` instead selects oversized cards
  (5090 at $0.40–0.49/hr) that evaluator sessions would mostly idle on.
- `inet_down_cost` varies about 20x between hosts ($0.0026–$0.052/GB in probes).
  At the expensive end, repeated base-weight downloads dominate the whole
  budget; the filter ceiling is a budget requirement, not an optimization.
- `gpu_arch=amd` and `gpu_arch=intel` both returned **zero** rentable offers
  (even unfiltered). The marketplace was NVIDIA-only at probe time; the
  query/contract stay vendor-agnostic and branch on `gpu_arch` for the
  container image (CUDA / ROCm / XPU torch builds).

## Cost re-estimate at about 50 clients

Batched sessions (25 deltas or 60 min trigger), bf16 weights (about 2 GB/session),
sparse deltas (about 48 MB): hourly cadence about $14/mo all-in at mid-grade
bandwidth pricing ($4.4 compute + about $9 bandwidth); per-round about $6/mo.
See `docs/VAST_EVALUATOR_DESIGN.md` for the full table and sensitivities
(dense deltas multiply delta ingress about 27x).

## To re-run the live step

1. Scoped Vast API key via 1Password Environment `<your-environment-id>`
   (`VASTAI_API_KEY`), injected with `op run --environment …` — requires
   op CLI ≥2.33 for the `--environment` flag (2.43.0 binary in `/.op-local/`).
2. `python vast-evaluator-poc/vast_driver.py --live --evaluator-onstart` — rents for
   minutes, destroys in `finally`, prints elapsed time and estimated
   compute cost.
3. `python vast-evaluator-poc/vast_driver.py --live --perf --type bid` — real-data perf
   run: registers the PoC SSH pubkey, clones the client repo in-instance,
   downloads HF bf16 weights, scores ng-eval-v1 windows, fetches
   `/root/perf_result.json` over SSH, destroys.

## Draft comment for CrowdGPT-Server#26 / #67

> PoC update on the “who owns the replay” question from #26 and the
> held-out-eval blocker in #67: I prototyped renting the evaluator as an
> ephemeral Vast.ai instance instead of putting a GPU on the coordinator
> host. Local plumbing is proven (presigned delta URLs → batched scoring →
> `judge_paired` verdicts; poison and corrupt-sha deltas rejected), and the
> live lifecycle is proven too: rented an interruptible RTX 4060 Ti at
> $0.0548/hr via the API, boot-to-running in 195 s, destroyed cleanly —
> total compute ≈ $0.003. At 50 clients a batched hourly evaluator is
> about $14/mo all-in, dominated by bandwidth rather than GPU time. A real-data
> run on a rented RTX A4000 scored the published bf16 weights over
> ng-eval-v1 windows at about 4.5 s/window (batch 1), and results were retrieved
> from inside the instance over SSH (account SSH keys register via the API;
> instances expose no password). Design:
> `docs/VAST_EVALUATOR_DESIGN.md`, harness and receipts in `vast-evaluator-poc/`.
> Remaining: a published evaluator image and production hardening (canary
> probes, spot re-verification). Fallback when the evaluator
> is down stays the legacy geometric gate — this never weakens today's
> posture.
