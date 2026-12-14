# Vast evaluator PoC — findings

Status: revised 2026-12-14 after #67 feedback. The per-delta design is
retired; the PoC now scores the published merged checkpoint once per round
(rent → score one checkpoint → destroy, no deltas, no gate). Local merged-
checkpoint receipt and contamination check pass (below). A new live
merged-checkpoint run was **not** executed this session — no Vast key was
available (`op` not signed in, no `VAST*` env/file; driver exits before
creating any instance) — so the live lifecycle evidence remains the
2026-12-13 receipt under "Superseded — per-delta design".

## Revised PoC (merged checkpoint)

Local scorer receipt, 2026-12-14 (`--count 2 --device cpu`, no renting;
`approx_compute_cost_usd=0.0` — nothing rented). CPU wall-time
(`secPerWindow` 119.865 s) is not comparable to the GPU figure below;
scoring on rented hardware uses the GPU path by default.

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
instance created`. Live attempt same day reached offer selection and
exited with `VAST_API_KEY/VASTAI_API_KEY not set` **before**
`create_instance` — no instance was rented and nothing was stranded.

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

## Harness-bug notes (still relevant)

- The stock PyTorch image lacks the `safetensors` package → onstart still
  `pip install -q safetensors` in `round_eval_onstart`.
- `bootstrap_iterations=0` is rejected by `evaluate()` → the scorer uses
  `reproduce_eval` defaults and does not pass it.
