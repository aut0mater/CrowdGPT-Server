# Vast evaluator design — per-round merged-checkpoint held-out loss

## 1. Status

Revised 2026-12-14 after feedback on CrowdGPT-Server#67 (jpmlima). Scope is
now the **per-round merged-checkpoint held-out loss**: rent an ephemeral
GPU, score the published merged checkpoint once, destroy. The per-delta
replay gate is parked (see §4–§5). This document replaces the earlier
per-delta design at the same path, so the #67 link stays valid.

## 2. Problem

#67: a ppl regression in the merged model is invisible, `heldoutLoss` in the
public round log is empty, and held-out evaluation is not runnable from a
plain checkout (`tools/eval_local.py` cannot start that way). The question
is who measures the merged model's held-out loss, and where that GPU time
runs, without putting a GPU on the coordinator host.

## 3. Scope

- Score the **published merged checkpoint** once per round on `ng-eval-v1`.
- **No deltas leave the server.** Only HF-published bf16 weights are fetched.
- **No gate change.** Purely observational: evaluator failure costs a
  number, never a verdict. Nothing here weakens or replaces the existing
  geometric gate.
- No production server code changes in this PoC (see §8 for the follow-up
  coordinator change, which is maintainer-owned).

## 4. Why per-delta scoring is parked

Real load is ~1,130 deltas/24 h (~100/h). Measured scoring cost is
~4.45 s/window × 8 windows ≈ 36 s/delta → ~100 % duty of one A4000 before
boot and download. There is no batching window to hide in: pools apply
online, per-pool, with no batch interval (`_complete_pool_sync`
`server.py:4500`, queue drain under `_apply_lock` `server.py:4569-4590`,
`apply_round_aggregation` `server.py:7575`); `ONLINE_AGG_MAX_BATCH`
(`server.py:1823`) is a burst-drain cap only. A batched verdict would land
~50 updates late (pools apply online ~7 s after passing, ~50 updates/h).

Live probe 2026-12-14 (`https://server.crowdgpt.net/fl/round_status`):
`current_round 3645`, `round_duration_hours 3.0`, `clients_in_round 43`,
`submitted_clients 21`, `activePools 28`, `poolSize 2`, `onlineQueueDepth 0`,
`global_step 4969`, `hfStaleSteps 128`, `hfUploadSteps 20`,
`objectiveGate.measured false`, `fallback legacy`.

A per-delta paired gate would need a standing GPU (~100 deltas/h × 36 s).
Parked, not deleted from the record: the 2026-12-13 per-delta receipts are
kept under "Superseded — per-delta design" in
`vast-evaluator-poc/FINDINGS.md`.

## 5. Gate sensitivity

`judge_paired` decides on a margin of `max(1e-4, 3σ, bf16_band)`
(`solo_check.py:87-124`; `DEFAULT_FLOOR = 1e-4`, `DEFAULT_SIGMAS = 3.0` at
`solo_check.py:36-37`; `MIN_PAIRED_WINDOWS = 4` at `solo_check.py:227`),
documented at ~2.1e-3 at n=4 and ~3.9e-3 at n=8 windows. That margin is far
coarser than the current ~1e-4/update improvement since step 1500, so a
paired per-delta gate belongs **next to** the geometric gate, never instead
of it. The merged-model metric in this PoC has no gate role at all, so
nothing runs beside or replaces `_legacy_cross_check_cohort`
(`server.py:7380`, dispatched by `_cross_check_path()` `server.py:7234-7241`,
default `CROWDGPT_GATE_FALLBACK = "legacy"` at `server.py:402`).
`set_replay_evaluator` (`server.py:7286`) stays unwired — it has no
production caller.

## 6. Architecture

```
round end
  -> driver rents one ephemeral Vast instance (cheapest viable offer)
  -> instance clones the client repo, downloads the pinned HF revision
  -> round_eval.py scores via tools/reproduce_eval.py (uniform self-check first)
  -> JSON retrieved over SSH
  -> instance destroyed in `finally`
```

Files: `vast-evaluator-poc/vast_driver.py` (lifecycle),
`vast-evaluator-poc/round_eval.py` (in-instance / local scorer),
`vast-evaluator-poc/check_eval_contamination.py` (§10),
`vast_search.py` (offer selection, §11).

## 7. Contract

`round_eval.py` emits exactly the keys the coordinator's `_round_eval`
consumes (`server.py:4377-4415`): `loss`, `ciLow`, `ciHigh`, `windows`,
`manifestSha256`, `modelSha256`, `source` — plus provenance: `repo`,
`revision`, `globalStep`, `engramSha256`, `clientCommit`, `seed`, `tokens`,
`gpu`, `seconds`, `secPerWindow`, `selfCheck`. `loss`/`ciLow`/`ciHigh` stay
decimal strings (as `EvalReport` produces them); the coordinator does
`float(loss)`.

## 8. Coordinator integration gap (not in this PoC)

A working evaluator alone does **not** fill `heldoutLoss` in online mode.
`heldoutLoss` is written by `PUB.end_round(..., heldout=held)`
(`public_log.py:135-156`, writer at `:153`), fed by `_pub_round_end`
(`server.py:4488-4496`) from `loss_ratchet_state["lastAcceptedLoss"]`, which
is set only in round mode (`_finish_with_loss_check`, `server.py:5540-5541`;
`held` from `server.py:5446`). In online mode it stays empty. The sidecar
result reaches only `nutrition.json` (`_write_nutrition`
`server.py:4417-4446`, gated on `ORCH is not None` at `server.py:4449`).

The coordinator change is ~2 lines in `_pub_round_end`: once per round, call
`_round_eval(held)` and pass its loss into `PUB.end_round(heldout=...)`.
That change is maintainer-owned and out of this PoC. Note also that
`_round_eval` posts `checkpoint: str(LATEST_CHECKPOINT_FILE)` (a local fp32
path) while this scorer evaluates the published bf16 revision and ignores
`checkpoint`; the two must be reconciled when wiring.

## 9. Model version and staleness

No hardcoded repo anywhere in the driver or scorer. The repo comes from the
client (`HF_MODEL_REPO_ID`, `client.py:963`; server mirror
`HF_REPO_ID = "Vxtzq/Crowd-v1.6"`, `server.py:285`) — the model in training
changes, and `client.py` knows which one. The revision is pinned by HF
commit sha, and every receipt records `modelSha256` / `engramSha256` plus
`globalStep` from `training_state.json` at that revision. (`reproduce_eval.py`
hardcodes `revision="main"`, which is why the scorer downloads the pinned
weights itself and passes explicit paths.)

Published weights lag the live model: at probe time `hfStaleSteps 128`,
`hfUploadSteps 20`. Uploads happen at `HF_UPLOAD_MAX_STEPS = 20` +
`HF_UPLOAD_MIN_INTERVAL_S` 25 min, or `HF_UPLOAD_INTERVAL_HOURS = 2`
(`server.py:4956-4983`, `:286-287`); `AGG_CHECKPOINT_EVERY = 10` at
`server.py:396`. Record the lag (`globalStep` vs live `global_step`) with
every receipt; a per-round number is a number about the last published
revision, not the live weights.

## 10. Contamination

`ng-eval-v1` was built from `Vxtzq/CrowdGPT-Pending` @
`a187a481d38c5c305e9183ed1e84b458928e0d89` (42 files in
`eval/ng-eval-v1/sources.json`, with `path`/`bytes`/`tokens`/`shard` and no
per-file sha256). Chronology per #67: ng-eval-v1 was built from Pending on
15 Nov; the last training chunk was added on 8 Nov — so the set should still
be clean, and stops being clean once pending files get merged. The dataset
is public and a listed path still resolves at `main`, so overlap with
training data cannot be ruled out from `sources.json` alone. Check via `vast-evaluator-poc/check_eval_contamination.py`, with its
stated limit: presence in Pending does not prove non-merge and byte identity
cannot be checked because `sources.json` records no per-file sha256.

Durable fix: `ng-eval-v2` reserving whole chunk indices through
`dataset_info["validChunkIndices"]` / `_reconcile_chunk_indices`
(`server.py:3039-3098`, `:1478`). That is server-side and out of this PoC.

## 11. Offer selection

`vast_search.py` policy: no `gpu_name` filter; `gpu_ram ≥ 8000`,
`reliability > 0.99`, `inet_down_cost < 0.01`, `direct_port_count ≥ 1`,
`cpu_ghz ≥ 3.0`, `cpu_cores_effective ≥ 8`, `inet_down ≥ 1000` Mb/s;
among offers not skipped via `CROWDGPT_SKIP_OFFERS`, with `dlperf ≥ 10`
and a non-E5 `cpu_name` (client-side in `vast_driver.py`), cheapest
`dph_total`. Market notes from
the 2026-12-13 probes still hold: sorting by `dlperf_per_dphtotal` selects
oversized cards (5090-class) that evaluator sessions would mostly idle on;
`inet_down_cost` varies ~20× between hosts, so the bandwidth ceiling is a
budget requirement, not an optimization; the marketplace was NVIDIA-only
at probe time (`gpu_arch=amd`/`intel` returned zero rentable offers).

## 12. Failure and fallback

No gate depends on the scorer, so failure means no number — the round
proceeds exactly as today. The driver polls SSH for `/root/round_eval.json`
with a 1800 s deadline, then prints the tail of the in-instance log and
destroys the instance anyway. Destroy stays in `finally`; cancelling the
driver bypasses it (lesson from 2026-12-13, see FINDINGS), so destroy
explicitly via the API if a run is interrupted.

## 13. Cost at the real cadence

Per session ≈ 195 s boot (measured 2026-12-13) + ~2 GB weight download +
~18 s build + 64 windows × ~4.45 s ≈ 285 s ≈ 500 s ≈ 0.14 GPU-h.
Rounds/day = 24 / `round_duration_hours` (3.0 → 8/day).
GPU-h/mo ≈ 0.14 × 8 × 30 ≈ 34 → ≈ $1.9 at $0.055/hr.
Bandwidth ≈ 2.05 GB × 240 ≈ 492 GB/mo → ≈ $2 at $0.004/GB, ≈ $26 at
$0.052/GB. Total ≈ **$4–27/mo**, bandwidth-dominated, with
`inet_down_cost < 0.01` keeping it at the low end. The old $14/mo
per-delta figure is **withdrawn**.

## 14. Rollout

- **P0 (this PoC):** merged-checkpoint scorer + receipts on
  `poc/vast-evaluator` (fork branch).
- **P1 (maintainer-owned):** coordinator records the number —
  `_pub_round_end` → `PUB.end_round(heldout=...)` (§8).
- **P2:** `ng-eval-v2` reserved chunks (§10).
- **Parked:** per-delta paired gate (needs a standing GPU:
  ~100 deltas/h × 36 s, §4–§5).

## 15. Open questions

- Windows per round: 64 default (±0.01 nats per `docs/NG_EVAL_SET.md`).
  Fewer windows = cheaper, wider CI; more = tighter CI, linear cost.
- bf16 published files: the scorer evaluates the published bf16 weights,
  not the live fp32 model; is that the number #67 wants next to training
  loss, or should it be labelled as such (it is, via `revision`)?
- Cadence: score every round, or every published HF revision (uploads are
  already step/interval-gated, §9)? Every-revision scoring decouples cost
  from round duration.
