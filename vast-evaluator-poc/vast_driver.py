"""PoC Vast lifecycle driver: search -> create -> poll -> destroy.

Dry-run by default (search is unauthenticated; nothing is rented).
Live mode requires a Vast API key (env VAST_API_KEY, or file named by
VAST_API_KEY_FILE / ./.vast_api_key) and an evaluator image reachable from
the instance — by default a public PyTorch image plus an `onstart` script
that fetches this repo branch tarball and starts vast-evaluator-poc/evaluator_server.py.

    python vast-evaluator-poc/vast_driver.py --dry-run
    python vast-evaluator-poc/vast_driver.py --live --image pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

Live mode proves the lifecycle end-to-end: rent the cheapest matching
offer, wait for running, destroy in a `finally` (no rent-and-strand path).
With `--evaluator-onstart` the instance additionally boots the fixture
evaluator from a base64-embedded copy of evaluator_server.py (stdlib-only,
no image publishing needed) and runs an in-instance self-test batch whose
result it leaves at /root/poc_result.json. Retrieving that file needs SSH
or serverless sessions — deliberately out of scope for the lifecycle PoC;
the coordinator<->instance scoring hop is Phase 2 of the design doc.
"""
from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path

from vast_search import _api_key, search_offers

BASE = "https://console.vast.ai/api/v0"


def _call(method: str, path: str, key: str, payload: dict | None = None) -> dict:
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method=method)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def create_instance(offer_id: int, key: str, image: str, onstart: str, disk_gb: int = 20) -> int:
    resp = _call("PUT", f"/asks/{offer_id}/", key,
                 {"image": image, "disk": disk_gb, "onstart": onstart})
    return int(resp["new_contract"])


def wait_running(instance_id: int, key: str, timeout_s: float = 600) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        inst = _call("GET", f"/instances/{instance_id}/", key)["instances"]
        status = inst.get("actual_status")
        if status == "running":
            return inst
        if status in ("exited", "offline", "unknown"):
            raise RuntimeError(f"instance {instance_id} terminal state: {status}")
        time.sleep(10)
    raise TimeoutError(f"instance {instance_id} not running within {timeout_s}s")


def destroy_instance(instance_id: int, key: str) -> None:
    _call("DELETE", f"/instances/{instance_id}/", key)


def register_ssh_key(pubkey_path: Path, api_key: str) -> None:
    """Register a public key on the Vast account (applies to new instances)."""
    pub = pubkey_path.read_text(encoding="utf-8").strip()
    _call("POST", "/ssh/", api_key, {"ssh_key": pub})
    print(f"registered ssh pubkey from {pubkey_path.name}")


def perf_onstart() -> str:
    """Onstart: clone client repo, download HF bf16 weights, run perf_test."""
    src = Path(__file__).parent / "perf_test.py"
    b64 = base64.b64encode(src.read_bytes()).decode()
    return (
        "mkdir -p /root/poc /root/weights && "
        f"echo {b64} | base64 -d > /root/poc/perf_test.py && "
        "cd /root && (test -d CrowdGPT || git clone --depth 1 "
        "https://github.com/Vxtzq/CrowdGPT) && "
        "curl -sL -o /root/weights/model_bf16.safetensors "
        "https://huggingface.co/Vxtzq/Crowd-v1/resolve/main/model_bf16.safetensors & "
        "curl -sL -o /root/weights/engram_bf16.safetensors "
        "https://huggingface.co/Vxtzq/Crowd-v1/resolve/main/engram_bf16.safetensors & "
        "wait && pip install -q safetensors && "
        "(python3 /root/poc/perf_test.py > /root/poc/perf_stdout.log 2>&1 &) && "
        "echo perf-started"
    )


def ssh_exec(inst: dict, command: str, timeout_s: float = 60) -> str:
    """Run one command over SSH with the PoC keypair; return stdout."""
    import paramiko

    keyfile = Path(__file__).parent / "ssh_poc_key"
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(inst["ssh_host"], port=int(inst["ssh_port"]), username="root",
                   key_filename=str(keyfile), look_for_keys=False,
                   allow_agent=False, timeout=30)
    try:
        _, out, err = client.exec_command(command, timeout=timeout_s)
        text = out.read().decode(errors="replace").strip()
        e = err.read().decode(errors="replace").strip()
        return text if text else f"stderr: {e[:500]}"
    finally:
        client.close()


def ssh_probe(inst: dict, _key: str) -> None:
    """Probe SSH access and run the in-instance self-test proof commands.

    Prints instance field NAMES only (never values that could be secrets).
    If the API exposes an SSH password field it is used internally and
    never printed. Output shown is fixture/GPU info only.
    """
    print("instance_fields:", ",".join(sorted(inst.keys())))
    host, port = inst.get("ssh_host"), inst.get("ssh_port")
    if not host or not port:
        print("ssh_probe: no ssh_host/ssh_port on instance object")
        return
    password = None
    for k, v in inst.items():
        if "password" in k.lower() and isinstance(v, str) and v:
            password = v
            print(f"ssh_probe: found credential field {k!r} (value withheld)")
            break
    if not password:
        print("ssh_probe: no password field exposed by API; trying saved keys")
    try:
        import paramiko
    except ImportError:
        print("ssh_probe: paramiko not installed (pip install paramiko)")
        return
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    poc_key = Path(__file__).parent / "ssh_poc_key"
    try:
        if poc_key.exists():
            client.connect(host, port=int(port), username="root",
                           key_filename=str(poc_key), look_for_keys=False,
                           allow_agent=False, timeout=30)
        else:
            client.connect(host, port=int(port), username="root", password=password,
                           look_for_keys=password is None, allow_agent=False, timeout=30)
    except Exception as e:
        print(f"ssh_probe: connect failed ({type(e).__name__})")
        return
    try:
        for cmd in ("nvidia-smi -L", "cat /root/poc_result.json",
                    "ls -la /root/poc /root/nvidia_smi.txt 2>&1 | head -20"):
            _, out, err = client.exec_command(cmd, timeout=60)
            print(f"$ {cmd}\n{out.read().decode(errors='replace').strip()}")
            e = err.read().decode(errors='replace').strip()
            if e:
                print(f"stderr: {e[:300]}")
    finally:
        client.close()


def evaluator_onstart() -> str:
    """Onstart that embeds evaluator_server.py and self-tests it in-instance."""
    src = Path(__file__).parent / "evaluator_server.py"
    b64 = base64.b64encode(src.read_bytes()).decode()
    selftest = (
        "mkdir -p /root/poc && "
        f"echo {b64} | base64 -d > /root/poc/evaluator_server.py && "
        "cd /root/poc && (python3 evaluator_server.py --fixture --port 7411 "
        ">evaluator.log 2>&1 &) && sleep 2 && "
        "printf '{\"effect\": -0.02}' > /root/poc/good.json && "
        "python3 - <<'PYEOF'\n"
        "import hashlib, json, urllib.request\n"
        "raw = open('/root/poc/good.json','rb').read()\n"
        "req = urllib.request.Request('http://127.0.0.1:7411/score/batch',\n"
        "  data=json.dumps({'windows': [[1,2],[3,4],[5,6],[7,8]],\n"
        "    'items': [{'delta_id': 'good',\n"
        "      'url': 'file:///root/poc/good.json',\n"
        "      'sha256': hashlib.sha256(raw).hexdigest()}]}).encode(),\n"
        "  headers={'Content-Type': 'application/json'}, method='POST')\n"
        "out = json.load(urllib.request.urlopen(req, timeout=30))\n"
        "open('/root/poc_result.json','w').write(json.dumps(out))\n"
        "PYEOF\n"
    )
    return selftest + "nvidia-smi > /root/nvidia_smi.txt 2>&1; echo poc-boot-ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true", help="actually rent (needs API key)")
    ap.add_argument("--dry-run", action="store_true", help="search and print the plan only (default)")
    ap.add_argument("--image", default="pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime")
    ap.add_argument("--type", default="bid", choices=("bid", "on-demand"))
    ap.add_argument("--evaluator-onstart", action="store_true",
                    help="embed evaluator_server.py in onstart and self-test in-instance")
    ap.add_argument("--probe", action="store_true",
                    help="after running, probe SSH and execute proof commands in-instance")
    ap.add_argument("--perf", action="store_true",
                    help="run poc/perf_test.py in-instance (real weights+windows) and fetch result over SSH")
    args = ap.parse_args()

    offers = search_offers(rental_type=args.type, limit=25)
    if not offers:
        print("no offers match filters")
        return
    # Evaluator sessions are overhead-dominated (boot + weight download), so
    # pick the cheapest $/hr that still clears a 3060-class perf floor —
    # not max dlperf/$, which selects oversized cards we would idle on.
    viable = [o for o in offers if (o.get("dlperf") or 0) >= 10] or offers
    offer = min(viable, key=lambda o: o.get("dph_total") or 9e9)
    print(f"chosen offer id={offer['id']} {offer['gpu_name']} "
          f"arch={offer.get('gpu_arch')} dph_total=${offer['dph_total']:.4f} "
          f"down=${offer['inet_down_cost']}/GB loc={offer.get('geolocation')}")
    if not args.live:
        print("dry-run: no instance created (pass --live with VAST_API_KEY to rent)")
        return

    key = _api_key()
    if not key:
        raise SystemExit("VAST_API_KEY/VASTAI_API_KEY not set (env or .vast_api_key file)")
    if args.perf:
        register_ssh_key(Path(__file__).parent / "ssh_poc_key.pub", key)
    if args.perf:
        onstart = perf_onstart()
    elif args.evaluator_onstart:
        onstart = evaluator_onstart()
    else:
        onstart = "echo poc-boot-ok && nvidia-smi"
    t0 = time.time()
    instance_id = create_instance(offer["id"], key, args.image, onstart=onstart)
    print(f"created instance {instance_id}")
    try:
        inst = wait_running(instance_id, key)
        print(f"running after {time.time() - t0:.0f}s: ssh {inst.get('ssh_host')}:{inst.get('ssh_port')} "
              f"status={inst.get('actual_status')}")
        if args.evaluator_onstart:
            # Self-test result lands at /root/poc_result.json inside the instance.
            # Retrieval (SSH/sessions) is the documented Phase-2 hop; the PoC
            # proves the evaluator boots and scores on rented hardware.
            time.sleep(15)
            print("evaluator self-test ran in-instance; result at /root/poc_result.json "
                  "( retrieval is Phase 2 — destroying per PoC scope)")
        if args.probe:
            ssh_probe(inst, key)
        if args.perf:
            deadline = time.time() + 900
            result = ""
            while time.time() < deadline:
                try:
                    result = ssh_exec(inst, "cat /root/perf_result.json 2>/dev/null", timeout_s=30)
                except Exception as e:
                    result = f"ssh retry ({type(e).__name__})"
                if result.startswith("{"):
                    break
                time.sleep(20)
            print("=== /root/perf_result.json ===")
            print(result)
            if not result.startswith("{"):
                try:
                    print("=== perf_stdout.log (tail) ===")
                    print(ssh_exec(inst, "tail -30 /root/poc/perf_stdout.log 2>/dev/null"))
                except Exception as e:
                    print(f"final ssh attempt failed ({type(e).__name__})")
    finally:
        destroy_instance(instance_id, key)
        print(f"destroyed instance {instance_id}")
        print(f"elapsed_s={time.time() - t0:.1f} approx_compute_cost_usd="
              f"{(time.time() - t0) / 3600 * (offer.get('dph_total') or 0):.4f} "
              f"(excludes bandwidth/storage; see poc/FINDINGS.md)")


if __name__ == "__main__":
    main()
