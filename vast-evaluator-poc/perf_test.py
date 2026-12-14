"""Real-data perf test, run INSIDE the rented instance.

Loads the published Crowd-v1 bf16 weights (downloaded from HF), scores
`count` ng-eval-v1 held-out windows with the production scorer
(crowdgpt_ng.loss_gate.client_logits_from_arrays), then scores a candidate
(base + seeded Gaussian perturbation) the same way. Writes timed JSON to
/root/perf_result.json. The perturbation is a throughput stand-in for a
real delta — same shapes, same forward passes; loss deltas are not judged.
"""
import json
import sys
import time
from pathlib import Path

REPO = Path("/root/CrowdGPT")
MODELP = Path("/root/weights/model_bf16.safetensors")
ENGRAMP = Path("/root/weights/engram_bf16.safetensors")
WINDOWS = 16


def main() -> None:
    sys.path.insert(0, str(REPO))
    import torch
    from crowdgpt_ng.eval import evaluate, load_manifest
    from crowdgpt_ng.loss_gate import client_logits_from_arrays, load_client_module

    result: dict = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                   "windows": WINDOWS, "seq_len": 2048}
    client = load_client_module(REPO)
    t0 = time.perf_counter()
    iw = client._load_safetensors_flat(str(MODELP), client.EXPECTED_MODEL_SIZE, "model weights")
    ie = client._load_safetensors_flat(str(ENGRAMP), client.EXPECTED_ENGRAM_SIZE, "engram weights")
    result["load_s"] = round(time.perf_counter() - t0, 2)
    manifest = load_manifest(REPO / "eval/ng-eval-v1/manifest.json")

    t0 = time.perf_counter()
    base_fn = client_logits_from_arrays(iw, ie, 2048)
    result["build_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    rep = evaluate(manifest, base_fn, root=REPO, count=WINDOWS,
                   bootstrap_iterations=100, model_id="Crowd-v1 bf16 base")
    result["base_score_s"] = round(time.perf_counter() - t0, 2)
    result["base_loss"] = rep.loss

    gen = torch.Generator().manual_seed(1234)
    noise = torch.randn(iw.shape, generator=gen, dtype=torch.float32) * 1e-3
    iw_cand = (iw.float() + noise).to(iw.dtype)
    cand_fn = client_logits_from_arrays(iw_cand, ie, 2048)
    t0 = time.perf_counter()
    rep2 = evaluate(manifest, cand_fn, root=REPO, count=WINDOWS,
                    bootstrap_iterations=100, model_id="base+noise candidate")
    result["cand_score_s"] = round(time.perf_counter() - t0, 2)
    result["cand_loss"] = rep2.loss

    total_windows = WINDOWS * 2
    result["sec_per_window"] = round(
        (result["base_score_s"] + result["cand_score_s"]) / total_windows, 3)
    result["windows_per_sec"] = round(
        total_windows / (result["base_score_s"] + result["cand_score_s"]), 2)
    # Extrapolation printed for the PoC report: 50 clients x 8 windows/objective-gate.
    result["est_s_for_50_clients_x8win"] = round(result["sec_per_window"] * 50 * 8, 1)
    Path("/root/perf_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
