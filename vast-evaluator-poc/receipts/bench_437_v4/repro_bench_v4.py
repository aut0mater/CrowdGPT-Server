#!/usr/bin/env python3
"""What bitwise-reproducible training would cost on this GPU (CrowdGPT issue #250).

usage:  python repro_bench.py PATH_TO_CROWDGPT_REPO [--batch 2] [--parts step,gemm,attn] [--out FILE]
        python repro_bench.py --compare HOST_A.json HOST_B.json

Run it with the Python of the client's venv. The gemm and attn parts also need CuPy, for a torch built with CUDA 12:
    pip install cupy-cuda12x nvidia-cuda-nvrtc-cu12

step  The training step from client.py as the client runs it on this card (its own autocast and torch.compile
      choices), in four fresh processes: two as is, two with torch.use_deterministic_algorithms(True). Same seed and
      data in all four. Reports tok/s and whether the weights end up bit-identical. If they do, two pool members on
      the same GPU model can compare weight hashes instead of deltas. If they don't, it reports how big the difference
      is compared with the update itself.
gemm  Every matmul shape in one micro-step: cuBLAS bf16 (what the client runs where bf16 is supported), cuBLAS fp32
      without TF32, and a fixed-order fp32 kernel whose result does not depend on the GPU. The fixed kernel's output on
      fixed inputs is hashed and compared with the hash a GTX 1080 Ti produced.
attn  Causal attention, 16 query / 4 KV heads, head dim 96, forward and forward + backward for one layer: SDPA bf16,
      SDPA fp32 and a fixed-order fp32 version. Same hash check against the 1080 Ti.

The report keeps the hash of every tensor at the start, after each warmup step and at the end. --compare reads two
reports from different machines and shows which tensors split first, and whether they were in RAM or on the GPU.

Nothing is written outside a temp dir except the JSON report.
"""
import argparse, hashlib, json, os, platform, subprocess, sys, tempfile, time, warnings

SEQ, LAYERS, VOCAB, DIM, H, HKV, HD = 2048, 24, 151669, 1536, 16, 4, 96
LOSS_CHUNK, KC = 256, 4096
LINEARS = [("wq", 1536, 1536), ("wk", 1536, 384), ("wv", 1536, 384), ("wo", 1536, 1536),
           ("w1", 1536, 2560), ("w2", 1536, 2560), ("w3", 2560, 1536)]
CHECK_GEMMS = [("wq forward", 4096, 1536, 1536), ("w3 forward", 4096, 1536, 2560), ("head input grad", 256, 1536, 151669)]
# blake2b-128 of the fixed-order outputs on the fixed inputs below, from a GTX 1080 Ti (Pascal, sm_61).
REF_1080TI = {
    "wq forward": "8742e24068cbda8c2cf966e91fde2239",
    "w3 forward": "cd47430af20f11ea20d4fca752cec500",
    "head input grad": "0096d5d12f1a17865638f6d52a409787",
    "attn O": "295f0acfff8e304cc7db3c2824b88e95",
    "attn dQ": "b0c859275c63dc78445223f3538782ed",
    "attn dK": "93272d3815ae4463c7b46a5b5391222f",
    "attn dV": "74e7e1025237669b85895cf7a5f4810a",
}


# ------------------------------------------------------------------------------------------------ part 1: the real step

def child_step(tree, mode, batch, warmup, steps, prefix):
    if mode == "det":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"      # has to be set before cuBLAS starts
    import random
    import numpy as np
    import torch

    seen = []

    def record(message, category, filename, lineno, file=None, line=None):
        text = f"{category.__name__}: {message}"
        if "determinis" in text.lower() and text[:300] not in seen:
            seen.append(text[:300])
    warnings.showwarning = record
    warnings.simplefilter("always")
    if mode == "det":
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    sys.path.insert(0, tree)
    sys.path.insert(0, os.path.join(tree, "scripts"))
    sys.path.insert(0, os.path.join(tree, "tools"))
    import bench_throughput as bench
    client = bench.load_client_module(tree)
    # 4.37 layout: placement sizing and the training step live in submodules.
    # bench.build(..., vram="auto") does the old manual memory_config poking
    # (auto-detect from the card, CROWDGPT_VRAM_GB still caps it).
    from crowdgpt.client.core import config as _cfg
    from crowdgpt.client.training.adamw import _MultiOpt, _build_optimizers
    from crowdgpt.client.training.cross_entropy import _fwl
    random.seed(1234); np.random.seed(1234); torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)
    model, dev, backend, cfg = bench.build("real", None, batch, None, "cuda", "auto")
    sl, bs = cfg["seq"], cfg["batch"]
    autocast = client.accel._pick_autocast(backend)
    ob, oe = _build_optimizers(model, 1e-4)
    opt = _MultiOpt([ob, oe])
    g = torch.Generator().manual_seed(7)
    xs = torch.randint(0, _cfg.VOCAB_SIZE, (warmup + steps, bs, sl), generator=g)
    ys = torch.randint(0, _cfg.VOCAB_SIZE, (warmup + steps, bs, sl), generator=g)

    def weights():
        whole, per, sample = hashlib.blake2b(digest_size=16), {}, []
        named = sorted(list(model.named_parameters()) + list(model.named_buffers()), key=lambda kv: kv[0])
        for name, t in named:
            b = t.detach().reshape(-1).cpu().contiguous()
            h = hashlib.blake2b(digest_size=12)
            h.update(memoryview(b.view(torch.uint8).numpy()))
            per[name] = h.hexdigest(); whole.update(per[name].encode())
            if b.is_floating_point():
                sample.append(b[::1009].float().numpy())
        return whole.hexdigest(), per, np.concatenate(sample)

    init_hash, init_per, init_sample = weights()
    trace = [init_per]      # hash of every tensor at the start and after each warmup step, outside the timed part
    _params = dict(model.named_parameters())
    def tensor_hash(name):
        t = _params.get(name)
        if t is None:
            return ""
        b = t.detach().reshape(-1).cpu().contiguous()
        h = hashlib.blake2b(digest_size=12)
        h.update(memoryview(b.view(torch.uint8).numpy()))
        return h.hexdigest()
    step_trace = []         # per-step hashes of engram.table.weight and wte.weight, warmup + measured

    def one(i):
        x, y = xs[i].to(dev), ys[i].to(dev)
        opt.zero_grad(set_to_none=True)
        loss, _ = _fwl(model, x, y, sl, autocast[0], autocast[1], 1.0, False, _cfg.LOSS_CHUNK)
        loss.backward()
        opt.step()
        return int(loss.detach().float().cpu().view(torch.int32).item())

    loss_bits = []
    for i in range(warmup):
        loss_bits.append(one(i))
        trace.append(weights()[1])
        step_trace.append([tensor_hash("engram.table.weight"), tensor_hash("wte.weight")])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(warmup, warmup + steps):
        loss_bits.append(one(i))
        step_trace.append([tensor_hash("engram.table.weight"), tensor_hash("wte.weight")])
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    final_hash, per, final_sample = weights()
    np.save(prefix + ".init.npy", init_sample)
    np.save(prefix + ".final.npy", final_sample)
    json.dump({"mode": mode, "batch": bs, "seq": sl, "steps": steps, "warmup": warmup,
               "seconds": seconds, "stepSeconds": seconds / steps, "tokPerSec": steps * bs * sl / seconds,
               "autocast": str(autocast[1]) if autocast[0] else "off", "attention": cfg.get("attention"),
               "compile": cfg.get("compile"), "compiledBlocks": cfg.get("compiledBlocks"),
               "optimizers": [type(o).__name__ for o in (ob, oe)],
               "placement": {"budgetGb": cfg.get("vramBudgetGb"), "gpuLayers": getattr(model, "gpu_layers", None),
                             "headOnGpu": getattr(model, "head_on_gpu", None), "engramOnGpu": getattr(model, "engram_on_gpu", None),
                             "checkpointing": getattr(model, "use_ckpt", None)},
               "peakReservedGb": round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2),
               "initHash": init_hash, "finalHash": final_hash, "perTensor": per, "lossBits": loss_bits,
               "trace": trace, "devices": {n: t.device.type for n, t in list(model.named_parameters()) + list(model.named_buffers())},
               "determinismWarnings": seen, "stepTrace": step_trace}, open(prefix + ".json", "w"))


def part_step(args, tmp):
    while True:
        res = step_runs(args, tmp)
        if res != "oom":
            return res
        if args.batch == 1:
            return {"error": "out of memory at batch 1"}
        print(f"  batch {args.batch} doesn't fit on this card, trying batch 1 (the other parts use it too)", flush=True)
        args.batch = 1


def step_runs(args, tmp):
    import numpy as np
    runs = []
    for i, mode in enumerate(("default", "det", "default", "det")):
        prefix = os.path.join(tmp, f"step{i}_{mode}")
        print(f"  run {i + 1}/4 ({'deterministic' if mode == 'det' else 'default'}) ...", flush=True)
        cmd = [sys.executable, os.path.abspath(__file__), args.tree, "--child", mode, prefix,
               "--batch", str(args.batch), "--warmup", str(args.warmup), "--steps", str(args.steps)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not os.path.exists(prefix + ".json"):
            if "outofmemoryerror" in (p.stderr or "").lower().replace(" ", ""):
                return "oom"
            tail = (p.stderr or p.stdout).strip().splitlines()[-15:]
            print("  failed:\n    " + "\n    ".join(tail))
            return {"error": tail}
        r = json.load(open(prefix + ".json"))
        print(f"    {r['tokPerSec']:.1f} tok/s, weights {r['finalHash'][:12]}", flush=True)
        runs.append(r)

    def compare(a, b, pa, pb):
        if a["finalHash"] == b["finalHash"]:
            return {"identical": True}
        ia, fa, fb = np.load(pa + ".init.npy"), np.load(pa + ".final.npy"), np.load(pb + ".final.npy")
        upd, diff = (fa - ia).astype(np.float64), (fa - fb).astype(np.float64)
        first = next((k for k, (x, y) in enumerate(zip(a["lossBits"], b["lossBits"])) if x != y), None)
        return {"identical": False,
                "differingTensors": sum(a["perTensor"][k] != b["perTensor"].get(k) for k in a["perTensor"]),
                "tensors": len(a["perTensor"]), "firstStepWithDifferentLoss": first,
                "maxDiffOverMaxUpdate": float(np.abs(diff).max() / max(np.abs(upd).max(), 1e-30)),
                "rmsDiffOverRmsUpdate": float(np.sqrt((diff ** 2).mean()) / max(np.sqrt((upd ** 2).mean()), 1e-30))}

    pre = [os.path.join(tmp, f"step{i}_{m}") for i, m in enumerate(("default", "det", "default", "det"))]
    keep = ("autocast", "attention", "compile", "compiledBlocks", "optimizers", "placement", "batch", "seq", "steps", "warmup")
    res = {"setup": {k: runs[0][k] for k in keep},
           "tokPerSec": {"default": [round(runs[0]["tokPerSec"], 1), round(runs[2]["tokPerSec"], 1)],
                         "deterministic": [round(runs[1]["tokPerSec"], 1), round(runs[3]["tokPerSec"], 1)]},
           "stepSeconds": {"default": (runs[0]["stepSeconds"] + runs[2]["stepSeconds"]) / 2,
                           "deterministic": (runs[1]["stepSeconds"] + runs[3]["stepSeconds"]) / 2},
           "peakReservedGb": {"default": runs[0]["peakReservedGb"], "deterministic": runs[1]["peakReservedGb"]},
           "sameStartingWeights": len({r["initHash"] for r in runs}) == 1,
           "defaultVsDefault": compare(runs[0], runs[2], pre[0], pre[2]),
           "deterministicVsDeterministic": compare(runs[1], runs[3], pre[1], pre[3]),
           "defaultVsDeterministic": compare(runs[0], runs[1], pre[0], pre[1]),
           "determinismWarnings": sorted(set(runs[1]["determinismWarnings"] + runs[3]["determinismWarnings"])),
           "tensors": sorted(runs[0]["perTensor"]), "devices": [runs[0]["devices"][k] for k in sorted(runs[0]["perTensor"])]}
    res["runs"] = [{"mode": r["mode"], "initHash": r["initHash"], "finalHash": r["finalHash"], "lossBits": r["lossBits"],
                    "hashes": [[h[k] for k in res["tensors"]] for h in r["trace"] + [r["perTensor"]]],
                    "stepTrace": r.get("stepTrace")} for r in runs]
    return res


def host_info(torch):
    cpu = platform.processor()
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"cpu": cpu, "threads": torch.get_num_threads(), "cpuCapability": torch.backends.cpu.get_cpu_capability()}


def compare_hosts(path_a, path_b):
    """Where two machines that ran the same thing stopped agreeing."""
    reports = [json.load(open(p)) for p in (path_a, path_b)]
    a, b = (r.get("step") or {} for r in reports)
    if "runs" not in a or "runs" not in b:
        sys.exit("both reports need the step part, from a version of this script that saves the hashes")
    for r, s in zip(reports, (a, b)):
        pl, h = s["setup"]["placement"], r["host"]
        print(f"{r['gpu']}, torch {r['torch']}, {h['cpu']} ({h['threads']} threads, {h['cpuCapability']}), "
              f"attention {s['setup']['attention']}, {pl['gpuLayers']}/24 layers on the GPU")
    if a["tensors"] != b["tensors"]:
        sys.exit("the two reports don't have the same tensors, so they ran different versions of the client")
    if [a["setup"][k] for k in ("batch", "seq", "steps", "warmup")] != [b["setup"][k] for k in ("batch", "seq", "steps", "warmup")]:
        sys.exit("the two reports used a different batch or number of steps")
    for key in ("attention", "autocast", "compile", "compiledBlocks"):
        if a["setup"][key] != b["setup"][key]:
            print(f"  warning: {key} is {a['setup'][key]} on one and {b['setup'][key]} on the other")
    warmup = a["setup"]["warmup"]
    when = ["at the start"] + [f"after step {i + 1}" for i in range(warmup)] + ["at the end"]
    for mode in ("default", "det"):
        ra, rb = ([r for r in s["runs"] if r["mode"] == mode] for s in (a, b))
        print(f"{'deterministic' if mode == 'det' else 'default'} mode")
        for s, runs in (("first", ra), ("second", rb)):
            if runs[0]["finalHash"] != runs[1]["finalHash"]:
                print(f"  the {s} machine doesn't repeat its own result, so differences below can come from that")
        ra, rb = ra[0], rb[0]
        if ra["finalHash"] == rb["finalHash"]:
            print("  bit-identical on both machines"); continue
        loss = next((i + 1 for i, (x, y) in enumerate(zip(ra["lossBits"], rb["lossBits"])) if x != y), None)
        print("  the loss never differs" if loss is None else f"  the loss first differs at step {loss}")
        for label, ha, hb in zip(when, ra["hashes"], rb["hashes"]):
            off = [k for k, (x, y) in enumerate(zip(ha, hb)) if x != y]
            if not off:
                print(f"  {label}: all {len(ha)} tensors match"); continue
            where = {}
            for k in off:
                place = {a["devices"][k], b["devices"][k]}
                where.setdefault("in RAM" if place == {"cpu"} else "on the GPU" if "cpu" not in place else "placed differently", []).append(a["tensors"][k])
            print(f"  {label}: {len(off)}/{len(ha)} differ, " + ", ".join(
                f"{len(v)} {w} ({', '.join(v[:4])}{', ...' if len(v) > 4 else ''})" for w, v in sorted(where.items())))


# ------------------------------------------------------------------------------------------------ fixed-order kernels

GEMM_SRC = r'''
extern "C" __global__ void __launch_bounds__(256)
fixed_sgemm(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
            int M, int N, int K, int KC)
{
    __shared__ __align__(16) float As[2][8][128];
    __shared__ __align__(16) float Bs[2][8][128];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int bm = blockIdx.y * 128, bn = blockIdx.x * 128;
    const int kb = blockIdx.z * KC, ke = min(K, kb + KC);
    C += (size_t)blockIdx.z * (size_t)M * (size_t)N;
    const int a_row = tid >> 1, a_k = (tid & 1) << 2;
    const int b_k = tid >> 5, b_col = (tid & 31) << 2;
    const float* Ap = A + (size_t)(bm + a_row) * K + a_k;
    const float* Bp = B + (size_t)b_k * N + bn + b_col;
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) acc[i][j] = 0.0f;
    float4 ra = *reinterpret_cast<const float4*>(Ap + kb);
    float4 rb = *reinterpret_cast<const float4*>(Bp + (size_t)kb * N);
    As[0][a_k + 0][a_row] = ra.x; As[0][a_k + 1][a_row] = ra.y; As[0][a_k + 2][a_row] = ra.z; As[0][a_k + 3][a_row] = ra.w;
    *reinterpret_cast<float4*>(&Bs[0][b_k][b_col]) = rb;
    __syncthreads();
    int buf = 0;
    for (int k0 = kb; k0 < ke; k0 += 8) {
        const bool more = (k0 + 8) < ke;
        if (more) {
            ra = *reinterpret_cast<const float4*>(Ap + k0 + 8);
            rb = *reinterpret_cast<const float4*>(Bp + (size_t)(k0 + 8) * N);
        }
#pragma unroll
        for (int kk = 0; kk < 8; kk++) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[buf][kk][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[buf][kk][64 + ty * 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[buf][kk][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[buf][kk][64 + tx * 4]);
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) acc[i][j] = __fmaf_rn(a[i], b[j], acc[i][j]);
        }
        if (more) {
            const int nb = buf ^ 1;
            As[nb][a_k + 0][a_row] = ra.x; As[nb][a_k + 1][a_row] = ra.y; As[nb][a_k + 2][a_row] = ra.z; As[nb][a_k + 3][a_row] = ra.w;
            *reinterpret_cast<float4*>(&Bs[nb][b_k][b_col]) = rb;
            __syncthreads();
            buf = nb;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int row = bm + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
        float* Cp = C + (size_t)row * N + bn;
        *reinterpret_cast<float4*>(Cp + tx * 4) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        *reinterpret_cast<float4*>(Cp + 64 + tx * 4) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
    }
}
'''

# The same kernel reading A transposed (At is [K, M] row-major), so P^T and dS^T need no copy. Only the loads into
# shared memory change; every output element still sums over K in the same order.
GEMM_TA_SRC = (GEMM_SRC.replace("fixed_sgemm(", "fixed_sgemm_ta(")
               .replace("const int a_row = tid >> 1, a_k = (tid & 1) << 2;", "const int a_k = tid >> 5, a_m = (tid & 31) << 2;")
               .replace("const float* Ap = A + (size_t)(bm + a_row) * K + a_k;", "const float* Ap = A + (size_t)a_k * M + bm + a_m;")
               .replace("float4 ra = *reinterpret_cast<const float4*>(Ap + kb);", "float4 ra = *reinterpret_cast<const float4*>(Ap + (size_t)kb * M);")
               .replace("As[0][a_k + 0][a_row] = ra.x; As[0][a_k + 1][a_row] = ra.y; As[0][a_k + 2][a_row] = ra.z; As[0][a_k + 3][a_row] = ra.w;",
                        "*reinterpret_cast<float4*>(&As[0][a_k][a_m]) = ra;")
               .replace("ra = *reinterpret_cast<const float4*>(Ap + k0 + 8);", "ra = *reinterpret_cast<const float4*>(Ap + (size_t)(k0 + 8) * M);")
               .replace("As[nb][a_k + 0][a_row] = ra.x; As[nb][a_k + 1][a_row] = ra.y; As[nb][a_k + 2][a_row] = ra.z; As[nb][a_k + 3][a_row] = ra.w;",
                        "*reinterpret_cast<float4*>(&As[nb][a_k][a_m]) = ra;"))
assert GEMM_TA_SRC.count("a_m") == 4 and "a_row" not in GEMM_TA_SRC, "transposed-A kernel source did not patch cleanly"


def f32_literal(f):
    import numpy as np
    return "__int_as_float(0x%08x)" % int(np.array(f, np.float32).view(np.uint32))


def attn_src():
    import numpy as np
    inv_ln2, ln2_hi, ln2_lo = np.float32(1.4426950408889634), np.float32(0.693145751953125), np.float32(1.428606765330187e-06)
    c = [np.float32(v) for v in (1.0, 1.0, 1 / 2, 1 / 6, 1 / 24, 1 / 120, 1 / 720, 1 / 5040)]
    # exp(x) for x <= 0 from separately rounded + and * only: reduction by ln 2, then a degree-7 polynomial.
    exp = "\n".join([
        "__device__ __forceinline__ float exp_fixed(float x) {",
        "    x = fmaxf(x, -87.0f);",
        f"    const float kf = rintf(__fmul_rn(x, {f32_literal(inv_ln2)}));",
        f"    const float r = __fsub_rn(__fsub_rn(x, __fmul_rn(kf, {f32_literal(ln2_hi)})), __fmul_rn(kf, {f32_literal(ln2_lo)}));",
        f"    float p = {f32_literal(c[7])};",
        *[f"    p = __fadd_rn(__fmul_rn(p, r), {f32_literal(v)});" for v in reversed(c[:7])],
        "    return __fmul_rn(p, __int_as_float(((int)kf + 127) << 23));",
        "}"])
    return exp + r'''
// One warp per row. Row sums: 32 strided partials, then those 32 added in order.
extern "C" __global__ void softmax_fwd(const float* __restrict__ S, float* __restrict__ P, int T, float scale)
{
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= T) return;
    const float* s = S + (size_t)i * T; float* p = P + (size_t)i * T;
    float m = __int_as_float(0xff800000);   // -inf
    for (int j = lane; j <= i; j += 32) m = fmaxf(m, __fmul_rn(s[j], scale));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float part = 0.0f;
    for (int j = lane; j < T; j += 32) {
        const float e = (j <= i) ? exp_fixed(__fsub_rn(__fmul_rn(s[j], scale), m)) : 0.0f;
        p[j] = e; part = __fadd_rn(part, e);
    }
    float l = 0.0f;
    for (int k = 0; k < 32; k++) l = __fadd_rn(l, __shfl_sync(0xffffffffu, part, k));
    for (int j = lane; j < T; j += 32) p[j] = __fdiv_rn(p[j], l);
}
extern "C" __global__ void rowdot(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ out, int rows, int d)
{
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (r >= rows) return;
    float part = 0.0f;
    for (int j = lane; j < d; j += 32) part = __fadd_rn(part, __fmul_rn(A[(size_t)r * d + j], B[(size_t)r * d + j]));
    float acc = 0.0f;
    for (int k = 0; k < 32; k++) acc = __fadd_rn(acc, __shfl_sync(0xffffffffu, part, k));
    if (lane == 0) out[r] = acc;
}
extern "C" __global__ void dsoft(const float* __restrict__ P, const float* __restrict__ dP, const float* __restrict__ Dl,
                                 float* __restrict__ dS, int T)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)T * T) return;
    dS[idx] = __fmul_rn(P[idx], __fsub_rn(dP[idx], Dl[idx / T]));
}
'''


class Fixed:
    """Fixed-order fp32 ops. Same spec as in the #250 comments:
    mm(A, B): per output element, K is cut into 4096-wide chunks; inside a chunk acc starts at 0 and does
    acc = fma(a_k, b_k, acc) for k in order; the chunk partials are added left to right."""

    def __init__(self, cp):
        import numpy as np
        self.cp, self.np = cp, np
        self.mm = cp.RawModule(code=GEMM_SRC).get_function("fixed_sgemm")
        self.mm_ta = cp.RawModule(code=GEMM_TA_SRC).get_function("fixed_sgemm_ta")
        mod = cp.RawModule(code=attn_src())
        self.soft, self.rowdot, self.dsoft = (mod.get_function(n) for n in ("softmax_fwd", "rowdot", "dsoft"))
        self.scale = np.float32(1.0 / np.sqrt(HD))

    @staticmethod
    def up(x, m):
        return (x + m - 1) // m * m

    def pad(self, x, r, c):
        cp = self.cp
        if x.shape == (r, c):
            return cp.ascontiguousarray(x)
        out = cp.zeros((r, c), cp.float32)
        out[:x.shape[0], :x.shape[1]] = x
        return out

    def matmul_padded(self, Ap, Bp):
        cp, np = self.cp, self.np
        Mp, Kp = Ap.shape
        Np = Bp.shape[1]
        S = (Kp + KC - 1) // KC
        out = cp.empty((S, Mp, Np), cp.float32)
        self.mm((Np // 128, Mp // 128, S), (256,), (Ap, Bp, out, np.int32(Mp), np.int32(Np), np.int32(Kp), np.int32(KC)))
        C = out[0]
        for s in range(1, S):
            C = C + out[s]
        return C

    def matmul(self, A, B):
        M, K = A.shape
        N = B.shape[1]
        Mp, Np, Kp = self.up(M, 128), self.up(N, 128), self.up(K, 8)
        return self.matmul_padded(self.pad(A, Mp, Kp), self.pad(B, Kp, Np))[:M, :N]

    def matmul_ta(self, At, B):
        """mm(At.T, B) without copying At.T. Needs M % 128 == 0 and K % 8 == 0 (true for T = 2048)."""
        cp, np = self.cp, self.np
        K, M = At.shape
        N = B.shape[1]
        Np = self.up(N, 128)
        Bp = self.pad(B, K, Np)
        S = (K + KC - 1) // KC
        out = cp.empty((S, M, Np), cp.float32)
        self.mm_ta((Np // 128, M // 128, S), (256,), (cp.ascontiguousarray(At), Bp, out, np.int32(M), np.int32(Np), np.int32(K), np.int32(KC)))
        C = out[0]
        for s in range(1, S):
            C = C + out[s]
        return C[:, :N]

    def head_fwd(self, q, k, v):
        cp, np = self.cp, self.np
        T = q.shape[0]
        S = self.matmul(q, cp.ascontiguousarray(k.T))
        P = cp.empty_like(S)
        self.soft(((T * 32 + 255) // 256,), (256,), (S, P, np.int32(T), self.scale))
        return P, cp.ascontiguousarray(self.matmul(P, v))

    def head(self, q, k, v, do):
        """One (batch, head): O, dQ, dK_h, dV_h."""
        cp, np = self.cp, self.np
        T = q.shape[0]
        P, O = self.head_fwd(q, k, v)
        dV = self.matmul_ta(P, do)
        dP = self.matmul(do, cp.ascontiguousarray(v.T))
        Dl = cp.empty(T, cp.float32)
        self.rowdot(((T * 32 + 255) // 256,), (256,), (do, O, Dl, np.int32(T), np.int32(HD)))
        dS = cp.empty_like(P)
        self.dsoft(((T * T + 255) // 256,), (256,), (P, dP, Dl, dS, np.int32(T)))
        dQ = self.matmul(dS, k) * self.scale
        dK = self.matmul_ta(dS, q) * self.scale
        return O, dQ, dK, dV

    def attention(self, q, k, v, do):
        """q, do: [B, 16, T, 96]; k, v: [B, 4, T, 96]. dK, dV sum the group's 4 heads in order."""
        cp = self.cp
        B = q.shape[0]
        O = cp.empty_like(q); dQ = cp.empty_like(q); dK = cp.zeros_like(k); dV = cp.zeros_like(v)
        for b in range(B):
            for g in range(HKV):
                accK = accV = None
                for h in range(g * (H // HKV), (g + 1) * (H // HKV)):
                    O[b, h], dQ[b, h], dk, dv = self.head(q[b, h], k[b, g], v[b, g], do[b, h])
                    accK = dk if accK is None else accK + dk
                    accV = dv if accV is None else accV + dv
                dK[b, g], dV[b, g] = accK, accV
        return O, dQ, dK, dV

    def attention_fwd(self, q, k, v):
        for b in range(q.shape[0]):
            for h in range(H):
                self.head_fwd(q[b, h], k[b, h // (H // HKV)], v[b, h // (H // HKV)])


def det_input(cp, rows, cols, salt, scale):
    """Same values on every machine: splitmix64 of the index, top 24 bits, mapped to [-0.5, 0.5) * scale (exact)."""
    kern = cp.ElementwiseKernel(
        "uint64 salt, float32 scale", "float32 out",
        """
        unsigned long long z = (unsigned long long)i + salt * 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        out = __fmul_rn(__fsub_rn(__fmul_rn((float)(z >> 40), 5.9604644775390625e-08f), 0.5f), scale);
        """, "det_input")
    out = cp.empty((rows, cols), cp.float32)
    kern(cp.uint64(salt), cp.float32(scale), out)
    return out


def digest(cp, x):
    h = hashlib.blake2b(digest_size=16)
    h.update(memoryview(cp.asnumpy(cp.ascontiguousarray(x))))
    return h.hexdigest()


def ref_match(name, got):
    ref = REF_1080TI.get(name)
    return None if ref is None else ref == got


def err_over_rms(torch, got, ref):
    """max |got - ref| / RMS(ref), against an fp64 reference, to show the fixed kernels compute the right thing."""
    got = got.double()
    return float((got - ref).abs().max() / ref.pow(2).mean().sqrt())


# ------------------------------------------------------------------------------------------------ part 2: matmuls

def gemm_counts(T, ckpt=True):
    """How many times each (M, N, K) runs in one micro-step of T tokens: forward once, or twice when activation
    checkpointing recomputes it, input grad and weight grad once, for the 7 linears of each layer, plus the tied head
    in 256-token chunks."""
    count = {}
    fw = 2 if ckpt else 1
    for _, din, dout in LINEARS:
        for shape, n in (((T, dout, din), fw * LAYERS), ((T, din, dout), LAYERS), ((dout, din, T), LAYERS)):
            count[shape] = count.get(shape, 0) + n
    chunks = T // LOSS_CHUNK
    for shape, n in (((LOSS_CHUNK, VOCAB, DIM), 2 * chunks), ((LOSS_CHUNK, DIM, VOCAB), chunks), ((VOCAB, DIM, LOSS_CHUNK), chunks)):
        count[shape] = count.get(shape, 0) + n
    return count


def torch_ms(torch, fn, reps=9):
    fn(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        s.record(); fn(); e.record(); e.synchronize(); ts.append(s.elapsed_time(e))
    return sorted(ts)[reps // 2]


def cupy_ms(cp, fn, reps=9):
    fn(); cp.cuda.Device().synchronize()
    s, e = cp.cuda.Event(), cp.cuda.Event()
    ts = []
    for _ in range(reps):
        s.record(); fn(); e.record(); e.synchronize(); ts.append(cp.cuda.get_elapsed_time(s, e))
    return sorted(ts)[reps // 2]


def free(cp, torch):
    cp.get_default_memory_pool().free_all_blocks()
    torch.cuda.empty_cache()


def part_gemm(args, fx, cp, torch):
    torch.backends.cuda.matmul.allow_tf32 = False
    T = args.batch * SEQ
    rows, tot = [], {"bf16": 0.0, "fp32": 0.0, "fixed": 0.0}
    for (M, N, K), n in gemm_counts(T, args.ckpt).items():
        a = torch.randn(M, K, device="cuda"); b = torch.randn(K, N, device="cuda")
        c = torch.empty(M, N, device="cuda")
        a16, b16 = a.bfloat16(), b.bfloat16(); c16 = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        t16 = torch_ms(torch, lambda: torch.mm(a16, b16, out=c16))
        t32 = torch_ms(torch, lambda: torch.mm(a, b, out=c))
        del a16, b16, c16
        Ap = fx.pad(cp.from_dlpack(a), fx.up(M, 128), fx.up(K, 8)); Bp = fx.pad(cp.from_dlpack(b), fx.up(K, 8), fx.up(N, 128))
        del a, b, c
        tf = cupy_ms(cp, lambda: fx.matmul_padded(Ap, Bp))
        del Ap, Bp
        free(cp, torch)
        row = {"M": M, "N": N, "K": K, "perMicroStep": n, "bf16Ms": round(t16, 3), "fp32Ms": round(t32, 3), "fixedMs": round(tf, 3)}
        print("   ", json.dumps(row), flush=True)
        rows.append(row)
        tot["bf16"] += n * t16; tot["fp32"] += n * t32; tot["fixed"] += n * tf
    check = {}
    for name, M, N, K in CHECK_GEMMS:
        A = det_input(cp, M, K, 1, 1.0); B = det_input(cp, K, N, 2, 1.0 / 32)
        C = cp.ascontiguousarray(fx.matmul(A, B))
        hsh = digest(cp, C)
        ref = torch.from_dlpack(A).double() @ torch.from_dlpack(B).double()
        check[name] = {"hash": hsh, "matches1080Ti": ref_match(name, hsh),
                       "maxErrOverRmsVsFp64": err_over_rms(torch, torch.from_dlpack(C), ref)}
        del A, B, C, ref
        free(cp, torch)
    return {"tokensPerMicroStep": T, "checkpointing": args.ckpt, "rows": rows, "perMicroStepSeconds": {k: round(v / 1e3, 3) for k, v in tot.items()},
            "bitwise": check}


# ------------------------------------------------------------------------------------------------ part 3: attention

def part_attn(args, fx, cp, torch):
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    gqa = "enable_gqa" in (F.scaled_dot_product_attention.__doc__ or "")

    def sdpa(q, k, v):
        if gqa:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        rep = H // HKV
        return F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True)

    B, T = args.batch, SEQ
    gen = torch.Generator(device="cuda").manual_seed(11)
    base = {n: torch.randn(*shape, device="cuda", generator=gen) for n, shape in
            (("q", (B, H, T, HD)), ("k", (B, HKV, T, HD)), ("v", (B, HKV, T, HD)), ("do", (B, H, T, HD)))}
    res = {"enableGqa": gqa}
    for dtype, tag in ((torch.bfloat16, "bf16"), (torch.float32, "fp32")):
        q, k, v, do = (base[n].to(dtype) for n in ("q", "k", "v", "do"))

        def fwd():
            with torch.no_grad():
                sdpa(q, k, v)

        def fwd_bwd(backend=None):
            qq, kk, vv = (t.detach().requires_grad_(True) for t in (q, k, v))
            if backend is None:
                sdpa(qq, kk, vv).backward(do)
            else:
                with sdpa_kernel([backend]):
                    sdpa(qq, kk, vv).backward(do)
        works = {}
        warnings.filterwarnings("ignore", category=UserWarning)   # SDPA explains every backend it skips
        for bk in [getattr(SDPBackend, n) for n in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH")
                   if hasattr(SDPBackend, n)]:
            try:
                fwd_bwd(bk); torch.cuda.synchronize(); works[bk.name] = "ok"
            except Exception as e:
                works[bk.name] = f"{type(e).__name__}: {str(e).splitlines()[0][:100]}"
        res[f"sdpa_{tag}"] = {"backendsThatRun": works, "fwdMs": round(torch_ms(torch, fwd, 5), 2),
                              "fwdBwdMs": round(torch_ms(torch, fwd_bwd, 5), 2)}
        print(f"    SDPA {tag}: {json.dumps(res[f'sdpa_{tag}'])}", flush=True)
        del q, k, v, do
        free(cp, torch)
    q, k, v, do = (cp.from_dlpack(base[n]) for n in ("q", "k", "v", "do"))
    res["fixed"] = {"fwdMs": round(cupy_ms(cp, lambda: fx.attention_fwd(q, k, v), 5), 2),
                    "fwdBwdMs": round(cupy_ms(cp, lambda: fx.attention(q, k, v, do), 5), 2)}
    print(f"    fixed fp32: {json.dumps(res['fixed'])}", flush=True)
    del q, k, v, do, base
    free(cp, torch)
    # bitwise check on fixed inputs, batch 1
    qd = det_input(cp, H * T, HD, 3, 1.0).reshape(1, H, T, HD)
    kd = det_input(cp, HKV * T, HD, 4, 1.0).reshape(1, HKV, T, HD)
    vd = det_input(cp, HKV * T, HD, 5, 1.0).reshape(1, HKV, T, HD)
    dod = det_input(cp, H * T, HD, 6, 1.0).reshape(1, H, T, HD)
    outs = fx.attention(qd, kd, vd, dod)
    q64, k64, v64 = (torch.from_dlpack(t).double().requires_grad_(True) for t in (qd, kd, vd))
    o64 = sdpa(q64, k64, v64)
    o64.backward(torch.from_dlpack(dod).double())
    refs = (o64.detach(), q64.grad, k64.grad, v64.grad)
    res["bitwise"] = {}
    for name, x, ref in zip(("attn O", "attn dQ", "attn dK", "attn dV"), outs, refs):
        x = cp.ascontiguousarray(x)
        hsh = digest(cp, x)
        res["bitwise"][name] = {"hash": hsh, "matches1080Ti": ref_match(name, hsh),
                                "maxErrOverRmsVsFp64": err_over_rms(torch, torch.from_dlpack(x), ref)}
    del qd, kd, vd, dod, outs, q64, k64, v64, o64, refs
    free(cp, torch)
    res["checkpointing"] = args.ckpt
    for key in ("sdpa_bf16", "sdpa_fp32", "fixed"):
        r = res[key]
        r["perMicroStepSeconds"] = round(LAYERS * ((r["fwdMs"] if args.ckpt else 0.0) + r["fwdBwdMs"]) / 1e3, 3)
    return res


# ------------------------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tree", nargs="?", help="path to a CrowdGPT client checkout (the folder with client.py)")
    ap.add_argument("--compare", nargs=2, metavar="JSON", help="show where two machines split, from their reports")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--parts", default="step,gemm,attn")
    ap.add_argument("--out", default=None)
    ap.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.compare:
        compare_hosts(*args.compare)
        return
    if not args.tree:
        ap.error("the path to the client checkout is missing")
    args.tree = os.path.abspath(args.tree)
    if args.child:
        child_step(args.tree, args.child[0], args.batch, args.warmup, args.steps, args.child[1])
        return
    if not os.path.isfile(os.path.join(args.tree, "client.py")):
        sys.exit(f"client.py not found in {args.tree}")
    import torch
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA GPU")
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    gpu = torch.cuda.get_device_name(0)
    report = {"gpu": gpu, "capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
              "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
              "os": platform.platform(), "host": host_info(torch), "batch": args.batch}
    print(f"{gpu}, torch {torch.__version__}, CUDA {torch.version.cuda}")
    args.ckpt = True     # the client checkpoints unless the card has room for every layer's activations
    with tempfile.TemporaryDirectory() as tmp:
        if "step" in parts:
            print("1. training step, default vs deterministic mode (each run builds and compiles the model)")
            report["step"] = part_step(args, tmp)
            report["batch"] = args.batch
            if "error" not in report["step"] and report["step"]["setup"]["placement"]["checkpointing"] is False:
                args.ckpt = False
        if "gemm" in parts or "attn" in parts:
            try:
                import cupy as cp
                fx = Fixed(cp)
                report["cupy"] = cp.__version__
            except Exception as e:
                major = (torch.version.cuda or "12").split(".")[0]
                print(f"CuPy is missing or can't compile ({type(e).__name__}: {str(e).splitlines()[0][:160]})\n"
                      f"  pip install cupy-cuda{major}x nvidia-cuda-nvrtc-cu{major}\nskipping the gemm and attn parts")
                fx = None
            if fx is not None and "gemm" in parts:
                print("2. matmuls of one micro-step: cuBLAS bf16, cuBLAS fp32, fixed-order fp32")
                report["gemm"] = part_gemm(args, fx, cp, torch)
            if fx is not None and "attn" in parts:
                print("3. attention, one layer: SDPA bf16, SDPA fp32, fixed-order fp32")
                report["attn"] = part_attn(args, fx, cp, torch)
    out = args.out or f"repro_bench_{gpu.replace(' ', '_')}.json"
    with open(out, "w") as f:
        json.dump(report, f)
    summary(report)
    print(f"\nfull results in {out}")


def summary(r):
    print("\n==== summary ====")
    s = r.get("step")
    if s and "error" in s:
        print("step: failed, the error is in the JSON")
    if s and "error" not in s:
        print(f"step: {s['setup']['autocast']} autocast, attention {s['setup']['attention']}, compile {s['setup']['compile']}"
              f" ({s['setup']['compiledBlocks']} blocks), optimizers {', '.join(s['setup']['optimizers'])}")
        pl = s["setup"]["placement"]
        print(f"  batch {s['setup']['batch']} x {s['setup']['seq']}, budget {pl['budgetGb']} GB, {pl['gpuLayers']}/24 layers on the GPU,"
              f" checkpointing {'on' if pl['checkpointing'] else 'off'}")
        print(f"  tok/s default {s['tokPerSec']['default']}, deterministic {s['tokPerSec']['deterministic']}")
        for key, label in (("defaultVsDefault", "default vs default"), ("deterministicVsDeterministic", "det vs det"),
                           ("defaultVsDeterministic", "default vs det")):
            c = s[key]
            if c["identical"]:
                print(f"  {label}: bit-identical weights")
            else:
                print(f"  {label}: different, {c['differingTensors']}/{c['tensors']} tensors, first loss difference at step "
                      f"{c['firstStepWithDifferentLoss']}, diff/update max {c['maxDiffOverMaxUpdate']:.2e} rms {c['rmsDiffOverRmsUpdate']:.2e}")
        if not s["sameStartingWeights"]:
            print("  warning: the runs did not start from the same weights, so the comparison above means little")
        if s["determinismWarnings"]:
            print("  ops without a deterministic version: " + " | ".join(w[:120] for w in s["determinismWarnings"]))
    g, a = r.get("gemm"), r.get("attn")
    if g:
        t = g["perMicroStepSeconds"]
        print(f"matmuls per micro-step: bf16 {t['bf16']} s, fp32 {t['fp32']} s, fixed fp32 {t['fixed']} s")
    if a:
        print(f"attention per micro-step: SDPA bf16 {a['sdpa_bf16']['perMicroStepSeconds']} s, SDPA fp32 "
              f"{a['sdpa_fp32']['perMicroStepSeconds']} s, fixed fp32 {a['fixed']['perMicroStepSeconds']} s")
    if g and a and s and "error" not in s:
        base = "bf16" if s["setup"]["autocast"] != "off" else "fp32"
        extra = (g["perMicroStepSeconds"]["fixed"] - g["perMicroStepSeconds"][base]
                 + a["fixed"]["perMicroStepSeconds"] - a[f"sdpa_{base}"]["perMicroStepSeconds"])
        step = s["stepSeconds"]["default"] * (g["tokensPerMicroStep"] / (s["setup"]["batch"] * s["setup"]["seq"]))
        print(f"fixed-order matmuls + attention instead of the {base} kernels: {extra:+.2f} s on a {step:.2f} s step"
              f" ({100 * extra / step:+.0f}%), not counting norms, RoPE, loss, embedding/Engram and the optimizer")
    for part in (g, a):
        if part:
            for name, c in part["bitwise"].items():
                m = c["matches1080Ti"]
                print(f"  {name}: {c['hash'][:16]}  " + ("no 1080 Ti reference" if m is None else
                                                          "same bits as the 1080 Ti" if m else "DIFFERENT from the 1080 Ti")
                      + f", max err vs fp64 {c['maxErrOverRmsVsFp64']:.1e} of RMS")


if __name__ == "__main__":
    main()
