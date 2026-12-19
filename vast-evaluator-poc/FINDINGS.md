# Vast evaluator PoC — findings

Status: revised 2026-12-14 after #67 feedback. The per-delta design is
retired; the PoC now scores the published merged checkpoint once per round
(rent → score one checkpoint → destroy, no deltas, no gate). Live merged-
checkpoint receipt (64 windows, GPU), local receipt, and contamination
check all pass (below). First live attempt 2026-12-14 failed pre-rent with
HTTP 400 `duplicate` on SSH-key registration (key already on the account);
`register_ssh_key` is now idempotent (GET-then-skip) and the re-run passed.

## Revised PoC (merged checkpoint)

Live receipt, 2026-12-14 (RTX 3070 Ti instance 65910470, `--count 64`):

```
chosen offer id=65391733 RTX 3070 Ti arch=nvidia dph_total=$0.0544 down=$6.51e-05/GB loc=New Jersey, US
ssh pubkey already registered (ssh_poc_key.pub)
created instance 65910470
running after 164s: ssh ssh4.vast.ai:25342 status=running
destroyed instance 65910470
elapsed_s=635.0 approx_compute_cost_usd=0.0096 (excludes bandwidth/storage)
```

Bandwidth on this host was $0.000065/GB × ~2.3 GB ≈ $0.0002, so all-in
≈ $0.0098 for the session. The fetched `/root/round_eval.json`:

```json
{
  "source": "vast_round_eval",
  "repo": "Vxtzq/Crowd-v1.6",
  "revision": "2366415fca85fe9cf61c8267b500c7daeffd867c",
  "globalStep": 5088,
  "modelSha256": "5cb5552090ea9d6a71ac9cdcedf50e9fe8b3726f6cccf4351129728a3f79bff0",
  "engramSha256": "549d4419a5c7158bcd7c6087efcb077fe5ce6fd6a16946d9aa133e2fc38b9165",
  "clientCommit": "ca04a2107c68ccc655cb961cd0ba12e539d0a72a",
  "manifestName": "ng-eval-v1",
  "manifestSha256": "be70f2cb3c7c597cd00cf0c58646e47f46059fb93660ae38e64c77c7de85bfcc",
  "modelId": "crowdgpt-client-4.30",
  "windows": 64,
  "tokens": 131072,
  "seed": 0,
  "loss": "4.630999",
  "ciLow": "4.569920",
  "ciHigh": "4.690385",
  "gpu": "NVIDIA GeForce RTX 3070 Ti",
  "seconds": {"download": 243.286, "score": 214.306, "total": 468.722},
  "secPerWindow": 3.349,
  "selfCheck": {"loss": "11.929284", "expectedLoss": "11.929284", "matchesExpected": true}
}
```

Scoring used the GPU (no `--device` passed in-instance → CUDA auto-detect;
3.349 s/window vs 119.865 s/window for the CPU local run below). This is
the maintainer's "~5 minutes for 64 windows, once per round" claim,
measured: 214.3 s scoring call, 635 s rented session end-to-end.

Second live receipt, same day (instance 65930619, RTX 3070 Ti,
`--count 64`, boot-to-running 31 s): rev `01bf5875…` @ 5205, loss
**4.626743** (CI 4.565453–4.685458), 3.342 s/window, download 357.9 s,
score 213.9 s, elapsed 624.2 s, destroyed cleanly. Consistent with the
first receipt (4.630999 @ 5088, 3.349 s/window) — loss and per-window
time both reproduce.

**Cost honesty note:** the search-quoted `dph_total` ($0.0550/hr) is the
bid price; this instance's record billed `dph_base` $0.1333/hr +
storage $0.0026/hr = **$0.1359/hr**, so the session's true compute cost
was ≈ $0.024, not the driver's $0.0095 estimate (which uses the quoted
rate). FINDINGS cost figures should use the billed rate; ~8 sessions/day
at ~600 s ≈ 1.33 GPU-h/day ≈ **$5.4/mo compute** at $0.1359/hr, plus
bandwidth at the host's `inet_down_cost` (~$0.000065/GB here → ~$0.04/mo;
worse hosts up to $0.01/GB → ~$18/mo).

Local scorer receipt, 2026-12-14 (`--count 2 --device cpu`, no renting;
`approx_compute_cost_usd=0.0` — nothing rented). CPU wall-time
(`secPerWindow` 119.865 s) is not comparable to the GPU figure above.
Note the revision differs from the live run (`79feeb17…` @ step 4979
here vs `2366415f…` @ 5088 live): the pinned revision tracks publishes,
which is the point of pinning.

```json
{
  "source": "vast_round_eval",
  "repo": "Vxtzq/Crowd-v1.6",
  "revision": "79feeb1710f71db6d42eb1c708d2eb638a30ec09",
  "globalStep": 4979,
  "modelSha256": "678ac0a088b0839cbb4a43ea240980b5f6e269ada7daeceadde5340224a64238",
  "engramSha256": "e3293bad478ae9b25109eadde8f7d2310f8c23e114e7b8dc87a3fe37f6ce74e7",
  "clientCommit": "ba81babfb21c31f3f8886e7908a487bac9d77f1e",
  "manifestName": "ng-eval-v1",
  "manifestSha256": "be70f2cb3c7c597cd00cf0c58646e47f46059fb93660ae38e64c77c7de85bfcc",
  "modelId": "crowdgpt-client-4.30",
  "windows": 2,
  "tokens": 4096,
  "seed": 0,
  "loss": "4.432942",
  "ciLow": "4.375310",
  "ciHigh": "4.490574",
  "gpu": "AMD Radeon RX 7900 XT",
  "seconds": {"download": 350.575, "score": 239.731, "total": 599.121},
  "secPerWindow": 119.865,
  "selfCheck": {"loss": "11.929284", "expectedLoss": "11.929284", "matchesExpected": true}
}
```

Fields, as required: `revision` 79feeb17…, `globalStep` 4979, `loss`
4.432942, `ciLow` 4.375310, `ciHigh` 4.490574, `windows` 2 (local smoke
count; production default 64), `secPerWindow` 119.865 (CPU),
`modelSha256` 678ac0a0…, `engramSha256` e3293bad…, `clientCommit`
ba81babf…, `manifestSha256` be70f2cb…, `gpu` AMD Radeon RX 7900 XT (name
reported via the torch CUDA API; scoring was explicitly `--device cpu`),
`seconds` download 350.575 / score 239.731 / total 599.121,
`approx_compute_cost_usd` 0.0 (local). The uniform self-check matches
ln(vocab_size) exactly, so the harness itself is sane before any client
weights are scored.

Contamination check, 2026-12-14 (`check_eval_contamination.py`, exit 0):

```
dataset: Vxtzq/CrowdGPT-Pending sha=092b1f38889cb5fe3d0ddba0a0ab9681a22b84eb revision=main
verdict: 42/42 present, 0 size_changed, 0 missing, 0 error — all present and size-unchanged
Limit: presence in Pending does not prove non-merge and byte identity cannot be checked because sources.json records no per-file sha256.
```

Dry-run, 2026-12-14: `chosen offer id=63745291 GB10 arch=nvidia
dph_total=$0.0170 down=$0.0026/GB loc=Cyprus, CY`, then `dry-run: no
instance created`. (An earlier same-day live attempt without a key exited
before `create_instance`; the keyed live receipt is above.)

## Maintainer (#67) claims — tested

- **Load (~1,130 deltas/24 h, ~100/h):** `/api/loss_history` and
  `/fl/loss_history` both return HTTP 403 unauthenticated this session, so
  the count is not independently reproducible from here; the route exists.
  Public `/fl/round_status` corroborates the setting: `round_duration_hours`
  3.0, ~50 clients in round, `objectiveGate.fallback` `legacy` with "held-out
  loss is not measured". Arithmetic at his figure: 100/h × 8 windows ×
  4.45 s ≈ 100 % of one A4000 (3.35 s/window live → ~75 % before
  boot/download per session). Per-delta remains parked.
- **Timing (online apply, median ~7 s, ~50 updates/h):** code path in
  design §4 (`server.py:4500`, `:4569-4590`, `:7575`); live
  `onlineQueueDepth` 0 at probe. No server-side timing log was re-derived.
- **Gate sensitivity (~3.9e-3 margin at 8 windows vs ~1e-4/update):**
  verified against `judge_paired`/`paired_margin` (`solo_check.py:87-124`,
  constants `:36-37`, `MIN_PAIRED_WINDOWS` `:227`). Not re-run as a gate —
  the paired path is deleted/parked on this branch, per scope.
- **Merged loss (~5 min / 64 windows, once per round):** measured live —
  214.3 s scoring call at 3.349 s/window (3070 Ti), 635 s total session.
- **v1 → v1.6 fix:** both receipts show repo `Vxtzq/Crowd-v1.6` resolved
  from `client.py` `HF_MODEL_REPO_ID` (no hardcoded repo in scorer/driver,
  grep-clean), pinned by differing HF shas across runs. `perf_test.py`
  (the other v1-hardcoding harness) is deleted.
- **Contamination chronology:** ng-eval-v1 was built from Pending on
  15 Nov, after the last training chunk (8 Nov) — clean until/unless
  pending files merge (maintainer, #67). Our check: all 42 sources still
  present and size-unchanged at Pending `main` today, consistent with
  not-yet-merged; the stated limit (no per-file sha256, presence ≠
  non-merge proof) stands. Durable fix remains ng-eval-v2 reserved chunks.

## Serverless prototype (2026-12-14) — ABANDONED

Decision (2026-12-14, user): do not use serverless. The NGC-template
deploy loaded fine (context receipt in-worker: download 175 s) but the
host could not reach `run.vast.ai:443` at all (`Connection reset by
peer` on every `/worker_status/` post; SSH-verified: HF and B2 egress
fine, `run.vast.ai` empty response), so the engine never marked the
worker ready and the client waited indefinitely. Combined with the
rolling-update churn and bare-SDK-venv issues below, the beta surface
is too flaky for this use; the instance driver above is the keeper
path (two clean live receipts). Endpoint deleted; verified 0
endpoints / 0 instances after cleanup. `serverless_deploy.py` is kept
in-tree as a record of the attempt.

`serverless_deploy.py` (Vast Deployments, beta): same `round_eval.py`
scorer behind a `@context` warm-up + `@remote score()`, `ttl=900`,
`cold_workers=1/max_workers=1`. Driver path untouched. Findings:

- **Uncapped run completed** on an RTX 5090 the engine chose for us
  (dlperf ~396): rev `4e6d0c09…` @ 5144, loss 4.636505 (CI
  4.575052–4.696069), 1.319 s/window CPU-NLL, client call 1049 s
  (provisioning-dominated). Oversized for a 3.8 GiB workload.
- **Hardware caps work**: `require()` now caps `gpu_ram<=16000`,
  `dlperf<=150`, `dph_total<=0.09` (market check 2026-12-14: $0.09 ≈
  median for the viable 8–16 GB tier; cheapest bid $0.034). Capped
  workers next recruited at dlperf 12–28. The capped GPU-NLL run was
  stopped at user request before its receipt — no capped receipt claimed.
- **SDK venv starts bare**: workers died on `No module named 'numpy'`,
  then `'torch'`. `use_system_python()` did not switch the lifecycle
  interpreter; `pip_install(torch>=2.6.0, numpy, safetensors, requests,
  huggingface_hub)` fixed it at the cost of minutes of billed `Loading`
  per cold worker. The NVIDIA NGC template
  (`nvcr.io/nvidia/pytorch:26.08-py3`, hash
  `50a855d63c87691d7894a83444f4878f`) is the candidate fix — its layout
  was not verified before cleanup (`/opt/conda` absent in one probe).
- **Rolling updates churn**: changing search filters via redeploy put
  the engine into create→destroy loops (~1 s per worker). Fresh
  endpoint + delete worked reliably; rolling did not.
- **GPU-NLL (`round_eval.py --gpu-nll`, opt-in)**: NLL on-device in
  float32 instead of the float64 CPU cast. Local equivalence vs the
  reproduce_eval reference on the same window/revision: loss diff
  **0.0 at 6 dp** (4.485710 both). Live timing comparison pending a
  capped receipt. Default path unchanged.
- **Cleanup (user-requested)**: endpoint deleted, orphan/stranded
  instances destroyed; verified 0 endpoints / 0 instances. Estimated
  prototype spend well under $1 of the $9 credit balance.

## What changed and why

| #67 point | Change that answers it |
|---|---|
| Load: ~1,130 deltas/24 h (~100/h) saturates one A4000 at 36 s/delta | Per-delta path deleted (`evaluator_server.py`, `perf_test.py`, `test_poc_local.py` removed); scorer runs once per round on the merged checkpoint instead |
| Timing: pools apply online ~7 s after passing (~50 updates/h), no batch interval | No verdict to deliver late — the number is observational, retrieved after the round; driver polls SSH up to 1800 s |
| Gate sensitivity: paired margin ~3.9e-3 at 8 windows vs ~1e-4/update | Merged-model metric has no gate role; `judge_paired` path parked, geometric gate untouched, `set_replay_evaluator` stays unwired |
| Scope: build "rent, score one checkpoint, destroy" first | `vast_driver.py --round-eval` + `round_eval.py`; keys match `_round_eval`'s contract exactly (see design §7) |
| Model version: v1 → v1.6 drift, hardcoded repo | No hardcoded repo/revision: repo from `client.py` `HF_MODEL_REPO_ID`, revision pinned by HF sha, `modelSha256`/`engramSha256`/`globalStep` in every receipt |
| Contamination: ng-eval-v1 sources public in Pending | `check_eval_contamination.py` (42/42 present, size-unchanged) with its stated limit; durable fix is ng-eval-v2 reserved chunks (design §10) |

## To re-run

Local scorer (no renting, ~2 GB one-time download):

```
PY vast-evaluator-poc/round_eval.py --client-repo D:/development/CrowdGPT --count 2 --device cpu --weights-dir C:/Users/chris/AppData/Local/Temp/round_eval_weights --out C:/Users/chris/AppData/Local/Temp/round_eval_local.json
```

Contamination:

```
PY vast-evaluator-poc/check_eval_contamination.py --client-repo D:/development/CrowdGPT
```

Live (needs a Vast key, e.g. via 1Password Environments with op ≥2.33):

```
op run --environment <environment-id> -- PY vast-evaluator-poc/vast_driver.py --live --round-eval --count 64 --type bid
```

`PY` = `C:/Users/chris/AppData/Local/CrowdGPT/.venv/Scripts/python.exe`
(has torch + requests; `paramiko` needed for SSH retrieval).

## Superseded — per-delta design

Kept as history; the files named here no longer exist on this branch.

### Lifecycle receipt (2026-12-13) — proved rent/destroy works; retired with per-delta mode

```
chosen offer id=64823095 RTX 4060 Ti arch=nvidia dph_total=$0.0548 down=$0.0026/GB loc=South Korea, KR
created instance 65723083
running after 195s: ssh ssh4.vast.ai:22326 status=running
evaluator self-test ran in-instance; result at /root/poc_result.json
destroyed instance 65723083
elapsed_s=210.6 approx_compute_cost_usd=0.0032 (excludes bandwidth/storage)
```

Proved: cheapest-viable offer selection, boot-to-running 195 s, destroy in
`finally`. Retired because the workload it served (per-delta scoring) does
not fit the real load/timing (see table above); the lifecycle machinery
itself is reused unchanged by `--round-eval`.

### SSH retrieval receipt (2026-12-13) — proved results come back over SSH; reused

The API exposes no SSH password field; an account with no registered keys
cannot SSH in at all (probe instance 65723781, cleanly destroyed, SSH auth
failed). Working route: `POST /api/v0/ssh` with a public key applies to new
instances; the driver registers `ssh_poc_key.pub` and retrieves in-instance
result files over SSH. This hop is exactly what `--round-eval` polls for
`/root/round_eval.json`.

### Real-data perf receipt (2026-12-13) — proved ~4.45 s/window on GPU; retired as a gate design

`perf_test.py` ran in-instance on a rented RTX A4000 (instance 65724471)
against the published bf16 weights and 16 ng-eval-v1 windows:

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

Proved the pipeline measures real weights end-to-end at ~4.5 s/window.
Retired as a per-delta gate design: 100 deltas/h × 8 windows × 4.45 s
saturates one A4000 continuously, and a paired margin of ~3.9e-3 at
8 windows is far coarser than the ~1e-4/update improvement. The 4.45
s/window figure is reused for the per-round cost estimate (design §13);
the old ~$14/mo per-delta cost figure is withdrawn. The first driver job
was cancelled manually after the `safetensors` crash (below); the instance
was destroyed explicitly via the API — cancelling the driver bypasses its
destroy-in-`finally` discipline.

## Later driver runs and bench tests (2026-12-14 to 2026-12-19)

- Run 4 (B2 prefetch, RTX 3060 on Xeon E5-2680 v4): weights landed in
  ~80 s from the B2 mirror and the scorer reused the hash-verified cache,
  but the host CPU made scoring crawl (~1.3 cores). Run killed, instance
  destroyed, no receipt. Lesson: `cpu_ghz` is a turbo rating and cannot
  exclude the 2016 E5 line; the driver now excludes E5 CPUs by
  `cpu_name` and floors `cpu_ghz`/`cpu_cores_effective`/`inet_down`.
- Run 5 (Ryzen 5 5500, RTX 5060 Ti, 183 Mbps link): killed during image
  pull after ~240 s. The search now floors `inet_down` at 1000 Mbps.
- Run 6 (Ryzen 7 8700F, RTX 5060 Ti): B2 refused the presigned GETs
  (Class B transaction/download cap exceeded on the bucket). The
  prefetch curl lacked `--fail`, so the XML error bodies were written to
  the cache files with exit 0. Fixed with `curl -sfSL --retry 3`,
  download to `.tmp`, then rename. Run killed, instance destroyed.
- B2 mirror size: 2.02 GB per revision (model 1.32 GB + engram 0.70 GB).
  Keep the latest two revisions (~4-5 GB). The binding constraint is
  transaction/download caps, not storage. R2 (zero egress) was discussed
  as the replacement; not implemented.
- Repro bench matrix (jpmlima's `repro_bench.py`, step part): see
  `BENCH_FINDINGS.md` in this directory and `receipts/bench/`. Headline:
  ROCm repeats bit-for-bit on one card; stock CUDA does not repeat
  because the Flash Attention backward is nondeterministic;
  `sdpa_chunkbwd` restores within-host reproducibility on CUDA at ~8%
  cost; cross-host hashes differ in every configuration tested.
  Posted to Vxtzq/CrowdGPT#250 and linked from the #67 reply.
- Session driver logs for runs 4-6 are in `receipts/session/`.

## Harness-bug notes (still relevant)

- The stock PyTorch image lacks the `safetensors` package → onstart still
  `pip install -q safetensors` in `round_eval_onstart`.
- `bootstrap_iterations=0` is rejected by `evaluate()` → the scorer uses
  `reproduce_eval` defaults and does not pass it.
