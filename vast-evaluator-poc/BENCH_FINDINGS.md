# Repro bench findings (CUDA/ROCm bitwise reproducibility)

Date: 2026-12-19. Bench: jpmlima's `repro_bench.py` gist, `step` part,
unmodified (`--parts step`). Same seed/data in all runs, batch 2 x 2048,
bf16 autocast, 3 warmup + 10 measured steps unless noted, four fresh
processes per configuration (default, det, default, det). The bench takes
one optimizer step per iteration, so 100 bench steps are 100 optimizer
steps. Posted summary: https://github.com/Vxtzq/CrowdGPT/issues/250#issuecomment-7873135661

Raw JSON receipts and card logs are in `receipts/bench/`. Per-run weight
hash prefixes exist only in the card logs (the bench summary JSON stores
comparisons, not per-run hashes), so treat the `.log` files as evidence.

## Results

| Configuration | default vs default | det vs det | default vs det | tok/s default / det |
|---|---|---|---|---|
| 7900 XT, eager, SDPA | identical | identical | identical | 4,608-4,912 / 4,588-4,591 |
| 7900 XT, aot_eager, SDPA | identical | identical | identical | 4,826-4,836 / 4,512-4,513 |
| 4070 Ti, compiled, Flash SDPA, torch 2.6 | 268/272 differ, 1.55% rms | 268/272, 1.53% | 268/272, 1.51% | 2,904-2,944 / 2,806-2,834 |
| 4070, compiled, Flash SDPA, torch 2.9.1 | 268/272, 1.56% | 268/272, 1.53% | 268/272, 1.50% | 2,557-2,629 / 2,543-2,568 |
| 4070, compiled, Flash SDPA, 100 steps | 268/272, 17.8% | 268/272, 14.1% | 268/272, 22.5% | 2,615-2,683 |
| 4070, eager (Triton hidden), Flash SDPA | 268/272, 1.56% | 268/272, 1.59% | 268/272, 1.57% | 638-667 / 540-557 |
| 4070, compiled, MATH SDPA forced | 1/272 (`wte`), sampled diff 0 | identical | 1/272 (`wte`) | 1,448-1,491 / 1,429-1,452 |
| 4070, compiled, `sdpa_chunkbwd` | identical | identical | 268/272, 1.42% | 2,416-2,455 / 2,329-2,333 |
| 2x RTX 3090, compiled, `sdpa_chunkbwd`, 24/24 GPU | identical within card* | identical within card, differs across cards | 268/272 on each card | 4,400-5,970 |

*Card A (Xeon) default runs differed in 1/272 tensors (`wte.weight`);
card B (EPYC) default runs were identical. See notes.

## Hosts and costs

| Run | Host | GPU | Cost |
|---|---|---|---|
| Local ROCm (eager + aot_eager) | local workstation | RX 7900 XT (gfx1100) | 0 |
| Baseline compiled Flash | Vast, Ireland, Ryzen 7 5700X | RTX 4070 Ti, $0.1622/h | $0.0085 (188 s) |
| Matrix leg 1 (compile-off, MATH) | Vast, Washington, EPYC 7452 5.3-core slice, RTX 4070 $0.1284/h | instance destroyed mid-matrix; partial 100-step runs discarded | ~$0.11 |
| Matrix leg 2 (100 steps, torch 2.9.1) | Vast, Missouri, Ryzen 9 3900X 24-core, RTX 4070 $0.0867/h | same offer as chunkbwd run | $0.041 (1,706 s) |
| Two-card MATH | A Vast Indiana i5-14400F $0.0776/h; B Vast Washington EPYC $0.1284/h | RTX 4070 x2 | $0.0133 + $0.0220 |
| Two-card 3090 chunkbwd | A Vast Estonia Xeon E5-2699 v3 $0.0822/h; B Vast Czechia EPYC 7402P $0.0837/h | RTX 3090 x2, 24/24 layers, budget ~21.8 GB | $0.0073 + $0.0074 |
| chunkbwd single | Vast, Missouri, Ryzen 9 3900X | RTX 4070, $0.1284/h | $0.0089 (261 s) |

Images: `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` (torch 2.6.0,
cu124); torch 2.9.1 variant pip-upgraded from the cu128 index. Local:
torch 2.13.0+rocm10.1.0, Python 3.11.18, client venv without Triton
(compile off in eager runs; `CROWDGPT_COMPILE_BACKEND=aot_eager` for the
aot runs).

## Per-run hashes (cross-host decisive values)

- 4070 pair, MATH+det: card A `1f26c220d092` (both det runs),
  card B `90ebbba57db0` (both det runs). Card B equals the matrix-leg-1
  host det hash exactly (same EPYC host class). Placements identical:
  11/24 GPU layers, 11 compiled blocks, budget 9.94 vs 9.99 GB.
- 3090 pair, chunkbwd+det: card A `6d9b0b35a9b6` (tok/s 5,518/5,578),
  card B `7189ba0fb677` (tok/s 5,872/5,967). Both 24/24 GPU layers,
  24 compiled blocks, budget 21.8 GB, `engramOnGpu: False`.
- 4070 chunkbwd single host: default `bfd29e2c8aa1` x2, det
  `95338c0bc71c` x2, tok/s default 2,416/2,455, det 2,329/2,333.
- Local ROCm: every run `015000b7e314...` (eager and aot_eager).

## Notes

- Mode must be uniform across peers. Deterministic mode changes numerics
  by design (cuBLAS workspace determinism, deterministic embedding
  backward), so default vs det differs even when each mode repeats.
- The lone differing tensor under MATH default mode is `wte.weight`.
  `F.embedding` backward uses `atomicAdd` on duplicate token ids in
  default mode. Deterministic mode uses a deterministic reduction. The
  difference never reached the loss (first divergence step: none; the
  tied head casts to bf16 next step). Sampled diffs read 0.0 because the
  bench samples every 1009th element.
- ROCm Flash backward was bit-identical in 10 repeated calls at the
  production shape (bf16, 16/4 heads, seq 2048) on gfx1100, despite the
  same warning text as CUDA. The warning comes from the generic HIP
  wrapper.
- Cross-host divergence persists with all blocks resident (3090 pair),
  but that test does not isolate GPU kernels: the Engram table stayed on
  CPU (`engramOnGpu: False`, CPU `_EngramAdam`) and `precompute_freqs`
  computes RoPE cos/sin on the host. Host-side numerics alone can
  explain the divergence. [INFERENCE] Runtime autotuning differences
  between hosts are another candidate for compiled runs; not isolated.
- At the 12 GB placement, 13/24 blocks stream from system RAM and tok/s
  measures the host CPU (503-695 tok/s on a 5-core EPYC slice vs ~2,600
  on a Ryzen 9 host, same GPU model). Do not compare tok/s across hosts
  at that placement.
- Divergence compounds: ~1.5% rms of the update at 10 steps grows to
  14-22% at 100 optimizer steps (compiled Flash, 4070, Ryzen host).

## How to reproduce

Local ROCm (7900 XT):

```
python repro_bench.py <client-tree> --parts step --out result.json
CROWDGPT_COMPILE_BACKEND=aot_eager python repro_bench.py <client-tree> --parts step --out result_aot.json
```

Vast Linux (per variant): rent an RTX 4070/3090 offer (image above),
clone the client repo, download the gist bench, then run the same
command with `--out /root/result.json`. Variants:

- compile-off: shadow `triton` with a module that raises `ImportError`
  on `PYTHONPATH` (client gate at `_apply_block_compile` then stays eager)
- MATH SDPA: `sitecustomize.py` on `PYTHONPATH` wrapping
  `torch.nn.functional.scaled_dot_product_attention` in
  `sdpa_kernel([SDPBackend.MATH])`
- chunkbwd: `CROWDGPT_ATTN=sdpa_chunkbwd` in the environment
- 100 steps: `--steps 100`
- torch 2.9.1: `pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128` first

## Update 2026-12-19: updated gist, per-tensor trace and cross-host compare

jpmlima updated the gist: the step part now saves per-tensor hashes at the
start and after each warmup step, and `--compare a.json b.json` reports the
first step at which two hosts disagree and whether the tensors sit in RAM
or on the GPU. We re-ran it on two RTX 4070 hosts. The i5-14400F Indiana
host from the first pair had no rentable 4070 offer that day, so card A is
a Ryzen 9 3950X host in California ($0.3222/h, 886 Mbps) and card B is the
same EPYC 7452 Washington host class as before ($0.1407/h). Card A ran the
MATH-forced step part and then the full parts with CuPy 14.3.0. Card B ran
the MATH-forced step part only. Both instances stopped after the runs.
Total cost about $0.10. Receipts: `receipts/bench_v2/` (JSONs, logs, and
the compare output).

Compare output (MATH SDPA, compiled, 11/24 layers on GPU on both hosts,
budget 9.92 GB on A and 9.99 GB on B):

- Deterministic mode: bit-identical on both machines. Final hash
  `90ebbba57db0` on both. This matches the earlier EPYC card B result.
- Default mode: the loss never differs. All 272 tensors match at the start
  and after warmup steps 1, 2 and 3. At the end, 1 of 272 tensors differs:
  `engram.table.weight`, which sits in RAM on both hosts. Within each host,
  default runs repeated identically and deterministic runs repeated
  identically.
- Tok/s: A (Ryzen 9) default 1,937/1,956, det 1,924/1,902. B (EPYC slice)
  default 700/690, det 621/648.

Full parts on card A (stock client settings, torch 2.6.0+cu124):

- Step part confirms the earlier stock-CUDA result: default vs default and
  det vs det each differ in 268/272 tensors at about 1.5% rms of the
  update. The Flash backward stays nondeterministic.
- Gemm part: all three fixed-order hashes match the GTX 1080 Ti reference
  (`wq forward`, `w3 forward`, `head input grad`).
- Attn part: all four fixed-order hashes match the reference (`attn O`,
  `dQ`, `dK`, `dV`). So the fixed-order kernels are bitwise portable
  across cards at these shapes, from Pascal to Ada.

Open points:

- The first pair (i5-14400F vs EPYC, MATH+det) diverged cross-host, while
  this pair (Ryzen 9 vs EPYC, MATH+det) is bit-identical cross-host. The
  i5 host remains the unexplained outlier. [INFERENCE] Thread count or
  CPU kernel selection on that host is the likeliest remaining suspect;
  this run had 16 threads on A and 32 on B and still matched in det mode.
- The default-mode split lands in `engram.table.weight` (CPU-resident)
  somewhere in the measured steps, after the warmup trace ends.
  [INFERENCE] The CPU Engram optimizer path reduces in thread-dependent
  order in default mode, and deterministic mode fixes that order.

## Update 2026-12-19 (later): per-step trace pinpoints the split at step 7

We modified the gist locally to hash `engram.table.weight` and
`wte.weight` after every step (3 warmup + 10 measured), and re-ran the
pair step-only. Modified script: `receipts/bench_v3/repro_bench_v3.py`
(also https://gist.github.com/aut0mater/0cab96848a2a215708a78c42d5dc6018).
Card A was a Ryzen 9 3900X in Missouri ($0.1489/h, budget 9.94 GB) and
card B another EPYC 7452 Washington unit ($0.1407/h, budget 9.99 GB, a
slower slice at about 431 tok/s). Both 11/24 layers on GPU. Total cost
about $0.07. Receipts: `receipts/bench_v3/`.

Results:

- First split: step 7 (the 4th measured step) in `engram.table.weight`
  for default mode. Steps 1 to 6 match in every comparison below.
  `wte.weight` never splits in any comparison.
- Cross-host default (A run 1 vs B run 1): engram splits at step 7.
- Within card B, default run 1 vs default run 3 also split at step 7:
  this B unit does not repeat its own default-mode result. Final hashes
  were `8ad1b34cf5ca` and `f37e5b5e3d25`. The previous B unit in the v2
  run did repeat. Default-mode Engram reproducibility depends on the
  host slice.
- Within card A, both default runs and both det runs end at
  `90ebbba57db0`, and the engram trace matches det at every step.
- Cross-host det: engram and wte traces identical at all 13 steps, final
  hash `90ebbba57db0` on both hosts. Det mode remains bit-identical
  cross-host, now on a third host pairing (3900X vs EPYC).

[INFERENCE] Step 7 is the first step whose data produces an Engram
update where the CPU reduction order changes the float result. Earlier
steps apparently do not trigger an order-sensitive reduction. On card
A the default-mode CPU path happens to stay on the deterministic result
at every step, which is host dependent, not a property to rely on.

## Update 2026-12-19 (later still): real Intel host confirms the vendor split

jpmlima identified the cross-host CPU split as MKL `torch.sqrt` taking a
different path on AMD (last-bit errors on about 17% of values) versus
Intel. He tested forcing MKL to treat his Ryzen as Intel, but not a real
Intel CPU. We ran the v3 trace script on a real Intel host: Xeon
E5-2690 v3 in the UK, RTX 4070, $0.0956/h, MATH SDPA forced. Receipts:
`receipts/bench_intel/` and `receipts/bench_intel2/`.

- First Intel run landed on a different placement (12/24 GPU layers,
  budget 10.06 GB) than every AMD run (11/24, 9.94 to 9.99 GB). Its
  compare output is kept as `compare_vs_amd_placement12.txt` and settles
  nothing on its own: block 11 sits on different devices and the loss
  splits at step 1 from placement numerics alone.
- Second Intel run forced `CROWDGPT_VRAM_GB=9.94`, giving the identical
  placement to the AMD 3900X run (11/24, 9.94 GB, head on GPU). All four
  runs (default and det) end at final hash `1f26c220d092`. That is
  exactly the final hash of the i5-14400F host from the first pair.
  Two Intel generations (2014 Xeon E5 v3 and Raptor Lake i5-14400F)
  agree with each other and disagree with all three AMD Zen 2 hosts
  (`90ebbba57db0`). The old i5 receipt (v1 script) stores no per-tensor
  finals, so the full hash string is the cross-check available there.
- Gist compare, Intel (Xeon) vs AMD (3900X), matched placement: all 272
  tensors match at the start. After step 1, 118 tensors differ, all in
  RAM (the CPU-resident blocks 11 to 23). The GPU-resident tensors still
  match. The loss first differs at step 2. Per-step trace: the Engram
  table first differs at step 1 and `wte.weight` at step 2.
- This matches the MKL sqrt mechanism: CPU-resident parameters update
  with CPU AdamW, whose `sqrt` differs by vendor at step 1. GPU
  parameters stay identical until the diverged CPU state feeds the
  step 2 forward pass. By the end, 268 of 272 tensors differ downstream.
- On the Intel host, default and det traces are identical at every step.
  The step 7 order-sensitive Engram reduction did not trigger there.
- Cost: about $0.023 plus $0.028. Both instances stopped afterwards.
  One det run on the Intel host dipped to 125.6 tok/s (host noise); its
  hash was unaffected.

## Update 2026-12-20: latest client (4.37) confirmation run passes

jpmlima reported the fix in 4.36 and asked for a run on the then-latest
client. The first attempt on current main failed in about 70 seconds:
the client restructure moved `bench_throughput` from `tools/` to
`scripts/` and the training step into submodules, so the gist could not
import it. Both instances were destroyed by the driver (about $0.007).
We patched the gist minimally for the new layout (submodule imports,
`bench.build(..., vram="auto")`) as `repro_bench_v4.py` in
`receipts/bench_437_v4/` (also
https://gist.github.com/aut0mater/e52552c892f45e878cc30f7a95e3339c).

Confirmation pair, step-only trace script, `CROWDGPT_VRAM_GB=9.94`
forced on both cards, client cloned from main at run time (commit
`1c0a794` recorded in both card logs):

- Card A: Xeon E5-2698 v4, Idaho, RTX 4070, $0.1778/h.
- Card B: EPYC 7452, Washington, RTX 4070, $0.1407/h.
- Placement identical on both: 11/24 GPU layers, budget 9.94 GB.
- All eight runs (default and det, both hosts) end at final hash
  `1f26c220d092`. That is the previous Intel hash: the AMD hosts now
  land on the Intel result.
- Gist compare: bit-identical on both machines in default mode and in
  det mode. Within each host, default vs det is also identical.
- Per-step trace: no Engram split at step 1 (vendor path gone), no
  split at step 7 (order-sensitive reduction gone or not triggered),
  and card B's default runs repeat each other this time. No first-diff
  step exists in any comparison.
- Tok/s: Intel default 515/518, det 548/547. AMD default 480/482,
  det 455/457.
- Cost: about $0.040 plus $0.031. Both instances stopped afterwards.
