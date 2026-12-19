Revised PoC	for #67: rent → score one published checkpoint → destroy.

jpmlima — thanks for the numbers; they retire the per-delta design I had
prototyped. Real load is ~1,130 deltas/24 h (~100/h), and at the measured
~4.45 s/window × 8 windows ≈ 36 s/delta, per-delta scoring saturates one
A4000 at ~100 % duty before boot/download. There is also no batching
window to hide in: pools apply online ~7 s after passing (~50 updates/h —
`_complete_pool_sync` `server.py:4500`, drain under `_apply_lock`
`server.py:4569-4590`; `ONLINE_AGG_MAX_BATCH` at `server.py:1823` is a
burst cap), so batched verdicts land ~50 updates late. And you were right
on sensitivity: `judge_paired`'s margin (~3.9e-3 at 8 windows) is far
coarser than the ~1e-4/update improvement — it belongs next to the
geometric gate, not instead of it. The merged-model number below has no
gate role at all; the paired per-delta gate is parked (it would need a
standing GPU: ~100 deltas/h × 36 s). No gate change, no deltas leave the
server.

What the branch now does instead (`poc/vast-evaluator`): once per round,
rent the cheapest viable Vast instance, clone the client repo in-instance,
download the pinned HF revision, score it on ng-eval-v1 via
`tools/reproduce_eval.py`, fetch the JSON over SSH, destroy in `finally`.
The scorer emits exactly the keys `_round_eval` consumes (`loss`, `ciLow`,
`ciHigh`, `windows`, `manifestSha256`, `modelSha256`, `source`) plus
provenance.

Live receipt from a rented RTX 3070 Ti (instance destroyed after;
635 s end-to-end, $0.0096 compute):

- repo `Vxtzq/Crowd-v1.6`, revision `2366415fca85fe9cf61c8267b500c7daeffd867c`,
  `globalStep` 5088 — the receipt records the published revision's step
  every time, so the lag vs live is visible (an earlier local run pinned
  `79feeb17…` @ 4979; the pin tracks publishes)
- loss 4.630999 (CI 4.569920–4.690385) over 64 windows / 131,072 tokens,
  `modelSha256` 5cb55520…, `engramSha256` 549d4419…,
  `manifestSha256` be70f2cb…, client commit ca04a210…
- 3.349 s/window on GPU (214 s scoring call) — your ~5 min for 64 windows
  checks out; uniform self-check matches ln(vocab_size) exactly

Model version is no longer hardcoded anywhere: repo from `client.py`'s
`HF_MODEL_REPO_ID`, revision pinned by HF commit sha, hashes +
`globalStep` from `training_state.json` in every receipt.

Contamination check (`check_eval_contamination.py`, exit 0): verdict:
42/42 present, 0 size_changed, 0 missing, 0 error — all present and
size-unchanged at Pending `main` (dataset sha 092b1f38…). With your
chronology — ng-eval-v1 built from Pending on 15 Nov, last training chunk
added 8 Nov, so clean until pending files merge — that's consistent with
not-yet-merged today. Stated limit: presence in Pending does not prove
non-merge and byte identity cannot be checked because sources.json records
no per-file sha256. Durable fix is ng-eval-v2 reserved chunks —
server-side, yours to schedule.

Cost at the real cadence (8 rounds/day at `round_duration_hours` 3.0):
per session ≈ 500 s ≈ 0.14 GPU-h → ≈ $1.9/mo compute at $0.055/hr;
bandwidth ≈ 492 GB/mo → ≈ $2 at $0.004/GB, ≈ $26 at $0.052/GB. Total
≈ $4–27/mo, bandwidth-dominated, and the `inet_down_cost < 0.01` filter
keeps it at the low end. The old $14/mo per-delta figure is withdrawn.

One coordinator change is needed for `heldoutLoss` to actually fill in
online mode, and it's yours: ~2 lines in `_pub_round_end`
(`server.py:4488-4496`) — call `_round_eval` once per round and pass its
loss into `PUB.end_round(heldout=...)`. Today `held` only comes from the
round-mode ratchet, so the field stays empty even with a working
evaluator; the sidecar result reaches only `nutrition.json`. Note
`_round_eval` posts a local fp32 `checkpoint` path while this scorer
evaluates the published bf16 revision — those need reconciling when
wiring. Nothing in this PoC touches server code.

Update on the reproducibility direction from the Dec 17 comments: I ran
jpmlima's `repro_bench.py` step part on ROCm and CUDA cards. The full
results are in https://github.com/Vxtzq/CrowdGPT/issues/250#issuecomment-7873135661.
Short version: stock ROCm is bit-identical run-to-run on one card. Stock
CUDA is not, because the Flash Attention backward kernel is
nondeterministic. The client's `sdpa_chunkbwd` kernel fixes within-host
reproducibility on CUDA at about 8% cost. Cross-host hashes still differ
in every configuration tested, including two RTX 3090s with all 24 blocks
resident on the GPU (the Engram table and RoPE freqs still run host-side
there). Bitwise pool comparison is therefore not yet a substitute for
scoring the merged checkpoint, which is what this branch does.

Branch: https://github.com/aut0mater/CrowdGPT-Server/tree/poc/vast-evaluator
Start with `docs/VAST_EVALUATOR_DESIGN.md`, then
`vast-evaluator-poc/FINDINGS.md` (receipts, incl. the superseded per-delta
ones) and `vast-evaluator-poc/round_eval.py`.
