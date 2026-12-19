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
