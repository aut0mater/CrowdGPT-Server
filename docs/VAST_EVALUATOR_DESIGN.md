# Vast.ai evaluator design

Status: proposal. No code in this document is implemented yet.

## Problem

The objective cross-check (`solo_check.select_by_objective`, wired through
`_objective_cross_check_cohort` in `server.py`) can only judge a delta if a
replay evaluator is registered with `set_replay_evaluator(...)`. In the public
server it never is: the coordinator host has no GPU (see CrowdGPT-Server#67),
so `CROWDGPT_GATE_FALLBACK = "legacy"` sends every pool through the geometric
cross-check. Geometry cannot distinguish colluding identical deltas from honest
agreement, which is the failure mode the objective gate exists to close.

This design supplies the missing evaluator as an **ephemeral Vast.ai GPU
instance** that the coordinator rents per batch, scores a batch of deltas
against held-out windows, reports per-window losses, and is destroyed.

## Goals / non-goals

Goals:

- Per-delta held-out replay verdicts (paired rule, `judge_paired`) for every
  submitted delta, at 50-client scale, for single-digit-to-low-teens dollars
  per month.
- Zero standing credentials, secrets, or state on rented hardware.
- If the evaluator is unreachable, behavior is exactly today's: geometric
  legacy gate. The evaluator must never become a single point of failure or a
  reason to accept unmeasured.

Non-goals:

- Moving matchmaking/aggregation to Vast. The coordinator stays a plain
  container on cheap CPU (existing Docker image).
- Running anchor training steps on Vast (later, same lifecycle fits).
- Replacing Hugging Face weight distribution.

## Architecture

```
 clients ──upload──▶ coordinator (VPS, existing server.py)
                        │  deltas staged in object store (R2/B2/S3)
                        │  presigned GET URLs, TTL about 2h, sha256-bound
                        ▼
                   batching queue (in coordinator)
                        │  trigger: 25 deltas OR 60 min OR round end
                        ▼
                   Vast lifecycle driver (coordinator)
                        │  1. POST /api/v0/bundles/   search offers
                        │  2. PUT  /api/v0/asks/{id}/ create instance
                        │  3. poll GET /api/v0/instances/{id}/ until running
                        │  4. POST /score/batch  (manifest below)
                        │  5. DELETE /api/v0/instances/{id}/
                        ▼
                   Vast instance (Docker, evaluator image)
                        │  pull base weights from public HF repo
                        │  GET each delta via presigned URL, verify sha256
                        │  score candidate vs base on fixed windows
                        ▼
                   verdicts ──▶ solo_check.judge_paired ──▶ survivors
                                (coordinator)                greedy flags
```

Phase 1 uses plain on-demand/interruptible instances driven by the REST API.
Phase 2 (optional) migrates the same evaluator container to Vast Serverless
with sessions for worker affinity; the `/score/batch` contract does not change.

## Batching

Per-delta or per-pool instances are wasteful: boot is 1–5 min and base weights
are about 2 GB (bf16) to about 4 GB (fp32 checkpoint + engram) per cold start.
Accumulate deltas and score in one warm session.

Trigger (whichever first): **25 deltas queued, 60 minutes elapsed, or round
end.** At 50 clients × 6 rounds/day that is roughly one session per hour,
about 25 deltas and about 200 window-scores (8 windows each) per session: a few minutes
of compute inside an about 10-minute billed session.

In online aggregation mode this delays a pool's verdict by at most the batch
interval; in round-end mode it aligns with aggregation for free.

## Evaluator contract

`POST /score/batch` on the instance (existing `tools/eval_service.py` shape,
extended):

```json
{
  "base": {
    "hf_repo": "Vxtzq/Crowd-v1", "revision": "<step>",
    "model_sha256": "…", "engram_sha256": "…", "dtype": "bf16"
  },
  "manifest": {"name": "ng-eval-v1", "sha256": "…", "windows": 8},
  "items": [
    {"delta_id": "…", "url": "<presigned, TTL about 2h>",
     "sha256": "…", "tokens": 12345}
  ]
}
```

Response: per item, the per-window losses of (base + delta) on the manifest
windows, plus base-weight per-window losses when the base step changed since
the last batch (coordinator caches them; paired judging needs both vectors).
Non-finite candidate loss is reported per item, never as a batch failure.

The instance applies each delta to the base, scores, and discards it — one
candidate resident at a time. Verdict math stays on the coordinator in
`solo_check` (stdlib-only, already tested): paired margin
`max(1e-4, 3σ of paired deltas, bf16_band)`, ≥4 windows required for a verdict
to count as measured (`MIN_PAIRED_WINDOWS`).

Manifest prerequisite: `tools/eval_local.py` must become standalone (issue
#67): bundle a fixed, hash-pinned held-out manifest (WikiText-2 test windows +
a never-handed-out slice of the training corpus) instead of importing
`crowdgpt_ng` from a sibling checkout.

## Offer selection

Live-priced marketplace; query at batch time, never hardcode an offer:

```json
POST https://console.vast.ai/api/v0/bundles/
{
  "verified": {"eq": true}, "rentable": {"eq": true},
  "num_gpus": {"eq": 1},
  "gpu_ram": {"gte": 8000},
  "reliability": {"gt": 0.99},
  "inet_down_cost": {"lt": 0.01},
  "direct_port_count": {"gte": 1},
  "order": [["dlperf_per_dphtotal", "desc"]],
  "type": "bid", "limit": 10
}
```

Deliberately **no `gpu_name` filter**: the acceptance criteria are capability
and price, not a vendor. Filters that matter, in order: `reliability > 0.99`
(host quality), `inet_down_cost` ceiling (bandwidth price varies about 20x
between hosts and is the dominant cost — see Costs), `gpu_ram ≥ 8000` MB
(bf16 weights+engram ≈2 GB + workspace; fp32 ≈4 GB), then best
`dlperf_per_dphtotal` / cheapest `dph_total`. Prefer `bid` (interruptible
≈ $0.043/hr at time of writing) with retry on a fresh offer; fall back to
`on-demand` (≈ $0.06/hr) after a preemption. Offer search is unauthenticated;
create/destroy use a scoped coordinator API key.

Vendor handling: read `gpu_arch` (`nvidia`/`amd`) from the chosen offer and
select the container image accordingly — CUDA torch image for NVIDIA, ROCm
torch image for AMD. The evaluator code only touches the `torch.cuda.*` API
surface, which ROCm satisfies, and scoring is paired *within one device*
(base and candidate on the same card), so vendor numeric differences mostly
cancel; the bf16 band is still measured per deployment as in PR #26. Note:
a live probe at design time found zero rentable AMD **and zero Intel**
offers on Vast (`gpu_arch=amd` and `gpu_arch=intel` both returned nothing,
even unfiltered) — in practice the marketplace was NVIDIA-only that day, but
nothing in the query or the contract assumes it, so AMD/Intel supply is
picked up for free if it appears. Intel is not hypothetical on the client
side: `client.py` already has a full XPU backend path (`torch.xpu` device
selection, VRAM budgeting, bf16 gating, `--backend xpu`), though the project
README still marks real Arc hardware as unverified. An Intel evaluator would
add a third image variant (torch XPU build) selected the same way. A
CPU-only offer is the degenerate case of the same policy and is acceptable
as a last resort (slow, but the batch contract and fallbacks already
handle it).

Instance hygiene: Docker image with the evaluator (per-arch tag),
`onstart` callback or poll `actual_status` with a timeout that treats
`exited`/`offline`/`unknown` as terminal (destroy and retry a different
offer — never poll forever while storage bills accumulate).

## Data flow and credentials

- Deltas live in the object store behind the existing grant design
  (`orchestrator/objects.py`): the coordinator mints **presigned single-object
  GET URLs, TTL ≈ batch lifetime (≤2 h), SHA-256-bound**. The worker verifies
  SHA-256 before scoring. No bucket credentials in Vast account settings, no
  Cloud Sync credential copying onto hosts for this path.
- Base weights come from the public HF repo over plain HTTPS — no token.
- The instance holds no coordinator secrets. Its injected
  `CONTAINER_API_KEY` can only start/stop/destroy itself.
- Coordinator-side Vast API key is scoped and lives only in the coordinator's
  environment. Prefer Secure Cloud hosts when available at similar price.
- Failure to verify a delta's SHA-256, or a non-finite delta, rejects that
  delta only.

Presigned URLs cannot be revoked before expiry; short TTLs plus per-object
binding are the mitigation. A leaked URL exposes one delta's weights — low
sensitivity by design.

## Failure and fallback policy

Priority order for a batch:

1. Score on Vast (bid first; one retry on a fresh offer after preemption,
   then one on-demand attempt).
2. If all attempts fail in about 15 min: fall back to today's behavior for those
   deltas — geometric legacy cross-check for the affected pools
   (`CROWDGPT_GATE_FALLBACK=legacy` semantics), log `objective_gate: degraded`
   via the existing `PUB.event` path, and surface it in
   `/fl/round_status:objectiveGate`. Never accept unmeasured merely because
   the evaluator is down.

Kill switches / budgets (env, coordinator-side):

- `CROWDGPT_VAST_EVALUATOR=off` — disable entirely (instant revert to legacy).
- `CROWDGPT_VAST_MAX_MONTHLY_USD` — coordinator tracks estimated spend
  (`dph_total × billed seconds` + bandwidth bytes × host rates); at cap, stop
  renting and degrade to legacy with a loud log line.
- Per-session hard timeout (30 min): destroy regardless of state.

## Costs at about 50 clients (estimates, live rates 2026-12)

Assumes 50 deltas/round, 6 rounds/day, 8 windows/delta, bf16 base weights
(about 2 GB/session), sparse deltas (about 48 MB).

| Cadence | GPU-hrs/mo | Compute | Bandwidth (about $0.005/GB) | Total |
|---|---|---|---|---|
| Per round (4 h) | about 29 | about $1.7 | about $4 | **about $6/mo** |
| Hourly | about 73 | about $4.4 | about $9 | **about $14/mo** |
| Every 30 min | about 134 | about $8.4 | about $17 | **about $25/mo** |
| Always-on 3060 | 730 | about $44 | about $2 | about $46/mo |

Bandwidth dominates and is host-dependent: at $0.052/GB (expensive hosts)
the hourly pattern balloons to about $100/mo — hence the `inet_down_cost` filter
is a correctness requirement for the budget, not an optimization. Dense
deltas (1.3 GB) multiply delta ingress about 27x; the sparse codec is already the
server default (`CLIENT_CODEC="sparse"`) and this design assumes it.

## Rollout

1. **P0 (prerequisite, no Vast):** standalone `eval_local` + bundled manifest
   (issue #67); evaluator image builds and scores a published checkpoint on
   CPU/GPU locally; `/score/batch` contract tests with a tiny fixture model.
2. **P1:** coordinator-side Vast driver (search/create/poll/destroy) behind
   `CROWDGPT_VAST_EVALUATOR`, mocked-API unit tests in the style of
   `tests/test_solo_check.py`; shadow mode: score batches, log verdicts,
   apply nothing (compare against legacy outcomes for a week).
3. **P2:** enforcing mode: objective verdicts replace legacy for scored
   batches; fallback ladder per above; `/fl/round_status` reports measured
   counts; spend tracking against the monthly cap.
4. **P3 (optional):** Vast Serverless + sessions migration; per-delta
   streaming instead of hourly batches if online-mode latency matters;
   anchor-step sessions reusing the same lifecycle.

## Open questions

- Windows per delta: 8 (margin ≈3.9e-3) vs 4 (minimum viable, margin ≈2.1e-3,
  half the compute — but compute is not the dominant cost; keep 8).
- bf16 vs fp32 base on the evaluator: bf16 halves weight-download bandwidth;
  measured bf16 band (1e-6…3.4e-5, PR #26) sits well inside the paired
  margin. Use bf16, keep `bf16_band` reporting.
- Who holds the object-store bucket long-term if Phase 2 (Workers/R2) also
  lands: evaluator reads must keep working with presigned URLs from either
  backend — the grant shape in `objects.py` is the contract either way.
