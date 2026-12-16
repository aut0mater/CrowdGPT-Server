"""PoC Vast lifecycle driver: search -> create -> poll -> destroy.

Merged-checkpoint mode: rent an ephemeral instance, score the published
merged checkpoint once on ng-eval-v1, retrieve the JSON over SSH, destroy.
No deltas leave the server and no gate depends on the result — purely
observational. Dry-run by default (search is unauthenticated; nothing is
rented). Live mode requires a Vast API key (env VAST_API_KEY/VASTAI_API_KEY,
or file named by VAST_API_KEY_FILE / ./.vast_api_key).

    python vast-evaluator-poc/vast_driver.py --dry-run
    python vast-evaluator-poc/vast_driver.py --live --round-eval --count 64 --type bid

Live mode proves the lifecycle end-to-end: rent the cheapest matching
offer, wait for running, poll for /root/round_eval.json over SSH, destroy
in a `finally` (no rent-and-strand path). Cancelling the driver bypasses
the `finally` — destroy explicitly via the API if that happens.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from vast_search import _api_key, search_offers

BASE = "https://console.vast.ai/api/v0"


def _call(method: str, path: str, key: str, payload: dict | None = None) -> dict:
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {path} -> HTTP {e.code}: {e.read().decode(errors='replace')[:400]}") from e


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
    """Register a public key on the Vast account (applies to new instances).

    Idempotent: the API 400s with `duplicate` when the key is already on
    the account, so list first and skip if the key material is present.
    """
    pub = pubkey_path.read_text(encoding="utf-8").strip()

    def _norm(k: str) -> str:
        parts = k.split()
        return " ".join(parts[:2]) if len(parts) >= 2 else k.strip()

    existing = _call("GET", "/ssh/", api_key)
    entries = existing if isinstance(existing, list) else []
    if any(_norm(e.get("public_key", "")) == _norm(pub) for e in entries if isinstance(e, dict)):
        print(f"ssh pubkey already registered ({pubkey_path.name})")
        return
    _call("POST", "/ssh/", api_key, {"ssh_key": pub})
    print(f"registered ssh pubkey from {pubkey_path.name}")


B2_HOST = "s3.us-east-005.backblazeb2.com"
B2_BUCKET = "crowdgpt-vast-poc"
B2_REGION = "us-east-005"


def _b2_presign_get(name: str, key_id: str, app_key: str, expires_s: int = 1800) -> str:
    """Short-lived signed GET URL for a private B2 object (SigV4 query auth).

    Lets the instance prefetch mirrored weights without the bucket being
    public and without credentials ever reaching the instance.
    """
    now = datetime.now(timezone.utc)
    amzdate = now.strftime("%Y%m%dT%H%M%SZ")
    datestamp = now.strftime("%Y%m%d")
    scope = f"{datestamp}/{B2_REGION}/s3/aws4_request"
    uri = f"/{B2_BUCKET}/{urllib.parse.quote(name)}"
    params = {
        "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
        "X-Amz-Credential": f"{key_id}/{scope}",
        "X-Amz-Date": amzdate,
        "X-Amz-Expires": str(expires_s),
        "X-Amz-SignedHeaders": "host",
    }
    canon_q = "&".join(f"{urllib.parse.quote(k, safe='')}={urllib.parse.quote(v, safe='')}"
                       for k, v in sorted(params.items()))
    canon = f"GET\n{uri}\n{canon_q}\nhost:{B2_HOST}\n\nhost\nUNSIGNED-PAYLOAD"
    sts = f"AWS4-HMAC-SHA256\n{amzdate}\n{scope}\n{hashlib.sha256(canon.encode()).hexdigest()}"

    def hm(k, m):
        return hmac.new(k, m.encode(), hashlib.sha256).digest()

    k = hm(("AWS4" + app_key).encode(), datestamp)
    k = hm(k, B2_REGION)
    k = hm(k, "s3")
    k = hm(k, "aws4_request")
    sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
    return f"https://{B2_HOST}{uri}?{canon_q}&X-Amz-Signature={sig}"


def round_eval_onstart(revision: str | None, count: int,
                       prefetch: list[tuple[str, str]] | None = None) -> str:
    """Onstart: clone fork + client repos, score in background.

    ``prefetch`` is (presigned URL, local path) pairs fetched from B2
    before scoring; round_eval's hash-verified cache then skips the HF
    download when they match the pinned revision.
    """
    rev = f" --revision {revision}" if revision is not None else ""
    # --fail is load-bearing: without it an HTTP error body (e.g. B2 cap
    # 403 XML) is written to dest with exit 0, silently poisoning the cache.
    # Prefetch failure itself is non-fatal: drop the temp file, record the
    # failure in /root/poc/prefetch.log (separate from the scorer log, whose
    # `>` redirect would truncate it), and continue so round_eval can fall
    # back to the HF download (its hash check rejects anything stale).
    pre = "".join(f"curl -sfSL --retry 3 -o {dest}.tmp '{url}' && mv {dest}.tmp {dest} "
                  f"|| {{ rm -f {dest}.tmp; echo \"prefetch-fail {dest}\" >> /root/poc/prefetch.log; }}; "
                  for url, dest in (prefetch or []))
    # Scorer comes from the fork branch clone: embedding it (raw or gzipped
    # base64) plus presigned URLs overflows the 16384-char onstart args cap.
    # Ordering dependency: the poc/vast-evaluator branch must contain this
    # round_eval.py (with its stage prints) before live runs rely on the
    # driver's tail echo; until then the instance evaluates branch head.
    return (
        "mkdir -p /root/poc /root/weights && " + pre +
        "cd /root && "
        "(test -d CrowdGPT-Server || git clone --depth 1 -b poc/vast-evaluator "
        "https://github.com/aut0mater/CrowdGPT-Server) && "
        "(test -d CrowdGPT || git clone --depth 1 "
        "https://github.com/Vxtzq/CrowdGPT) && "
        "pip install -q safetensors && "
        f"(python3 /root/CrowdGPT-Server/vast-evaluator-poc/round_eval.py "
        f"--client-repo /root/CrowdGPT --count {count}{rev} "
        "--out /root/round_eval.json > /root/poc/round_eval_stdout.log 2>&1 &) && "
        "echo round-eval-started"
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
    """Probe SSH access and run the in-instance proof commands."""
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
        for cmd in ("nvidia-smi -L", "cat /root/round_eval.json",
                    "ls -la /root/poc /root/weights 2>&1 | head -20"):
            _, out, err = client.exec_command(cmd, timeout=60)
            print(f"$ {cmd}\n{out.read().decode(errors='replace').strip()}")
            e = err.read().decode(errors='replace').strip()
            if e:
                print(f"stderr: {e[:300]}")
    finally:
        client.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", action="store_true", help="actually rent (needs API key)")
    ap.add_argument("--dry-run", action="store_true", help="search and print the plan only (default)")
    ap.add_argument("--image", default="pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime")
    ap.add_argument("--type", default="bid", choices=("bid", "on-demand"))
    ap.add_argument("--probe", action="store_true",
                    help="after running, probe SSH and execute proof commands in-instance")
    ap.add_argument("--round-eval", action="store_true",
                    help="score the published merged checkpoint in-instance and fetch result over SSH")
    ap.add_argument("--revision", default=None,
                    help="HF revision to pin (default: resolve main in-instance)")
    ap.add_argument("--count", type=int, default=64, help="held-out windows to score")
    ap.add_argument("--b2-prefetch", action="store_true",
                    help="prefetch pinned-revision weights from the B2 mirror via "
                         "presigned URLs (needs --revision and B2_KEY_ID/B2_APP_KEY env)")
    args = ap.parse_args()

    if args.b2_prefetch:
        if not args.round_eval:
            raise SystemExit("--b2-prefetch requires --round-eval")
        if not args.revision:
            raise SystemExit("--b2-prefetch requires --revision (mirror is keyed by revision)")
        if not os.environ.get("B2_KEY_ID") or not os.environ.get("B2_APP_KEY"):
            raise SystemExit("--b2-prefetch requires B2_KEY_ID/B2_APP_KEY env vars")

    offers = search_offers(rental_type=args.type, limit=25)
    if not offers:
        print("no offers match filters")
        return
    # Evaluator sessions are overhead-dominated (boot + weight download), so
    # pick the cheapest $/hr that still clears a 3060-class perf floor —
    # not max dlperf/$, which selects oversized cards we would idle on.
    skip = set()
    for _x in os.environ.get("CROWDGPT_SKIP_OFFERS", "").split(","):
        _x = _x.strip()
        if not _x: continue
        try: skip.add(int(_x))
        except ValueError: print(f"warning: ignoring non-integer CROWDGPT_SKIP_OFFERS entry {_x!r}")
    # cpu_ghz is turbo rating, so it cannot exclude the 2016-era E5 Xeons
    # (E5-2680 v4 turbos to 3.3 GHz but bases at 2.4). cpu_name is returned
    # on offers though not filterable via the API; exclude the E5 line
    # (ended 2017) client-side. The scorer is CPU-bound per window.
    def _modern_cpu(o):
        return "E5-" not in (o.get("cpu_name") or "")
    # The skip list is a hard exclusion: it is never dropped by the fallback.
    eligible = [o for o in offers if o.get("id") not in skip]
    if not eligible:
        print(f"no eligible offers (offers={len(offers)}, all excluded via CROWDGPT_SKIP_OFFERS)")
        return
    viable = [o for o in eligible
              if (o.get("dlperf") or 0) >= 10 and _modern_cpu(o)] or eligible
    offer = min(viable, key=lambda o: o.get("dph_total") or 9e9)
    print(f"offers={len(offers)} eligible={len(eligible)} viable={len(viable)} "
          f"(dlperf>=10, not skipped, non-E5 cpu"
          f"{', fallback: no offer cleared the filters' if viable is eligible else ''})")
    print(f"chosen offer id={offer['id']} {offer['gpu_name']} "
          f"arch={offer.get('gpu_arch')} dph_total=${offer['dph_total']:.4f} "
          f"down=${offer['inet_down_cost']}/GB loc={offer.get('geolocation')} "
          f"cpu={offer.get('cpu_name')} ghz={offer.get('cpu_ghz')} "
          f"cores_eff={offer.get('cpu_cores_effective')} dlperf={offer.get('dlperf')} "
          f"inet_down={offer.get('inet_down')}")
    if not args.live:
        print("dry-run: no instance created (pass --live with VAST_API_KEY to rent)")
        return

    key = _api_key()
    if not key:
        raise SystemExit("VAST_API_KEY/VASTAI_API_KEY not set (env or .vast_api_key file)")
    if args.round_eval:
        register_ssh_key(Path(__file__).parent / "ssh_poc_key.pub", key)
        prefetch = None
        if args.b2_prefetch:
            kid, ksecret = os.environ["B2_KEY_ID"], os.environ["B2_APP_KEY"]
            prefetch = [
                (_b2_presign_get(f"{args.revision}/model_bf16.safetensors", kid, ksecret), "/root/weights/model_bf16.safetensors"),
                (_b2_presign_get(f"{args.revision}/engram_bf16.safetensors", kid, ksecret), "/root/weights/engram_bf16.safetensors"),
                (_b2_presign_get(f"{args.revision}/provenance.json", kid, ksecret), "/root/weights/provenance.json"),
            ]
            print(f"B2 prefetch enabled for revision {args.revision} (presigned, 1800s)")
        onstart = round_eval_onstart(args.revision, args.count, prefetch)
    else:
        onstart = "echo poc-boot-ok && nvidia-smi"
    t0 = time.time()
    instance_id = create_instance(offer["id"], key, args.image, onstart=onstart)
    print(f"created instance {instance_id}")
    try:
        inst = wait_running(instance_id, key)
        print(f"running after {time.time() - t0:.0f}s: ssh {inst.get('ssh_host')}:{inst.get('ssh_port')} "
              f"status={inst.get('actual_status')}")
        if args.probe:
            ssh_probe(inst, key)
        if args.round_eval:
            deadline = time.time() + 1800
            result = ""
            last_log = ""
            while time.time() < deadline:
                try:
                    result = ssh_exec(inst, "cat /root/round_eval.json 2>/dev/null", timeout_s=30)
                except Exception as e:
                    result = f"ssh retry ({type(e).__name__})"
                if result.startswith("{"):
                    break
                # Echo in-instance progress so the driver log shows stages live.
                try:
                    tail = ssh_exec(inst, "tail -3 /root/poc/round_eval_stdout.log 2>/dev/null; "
                                          "tail -3 /root/poc/prefetch.log 2>/dev/null",
                                    timeout_s=30).strip()
                    # ssh_exec fallback ("stderr: ..." with empty stdout), not instance output.
                    if tail == "stderr:" or (tail.startswith("stderr: ") and not tail[8:].strip()): tail = ""
                    if tail and tail != last_log:
                        last_log = tail
                        print(f"[{time.time() - t0:.0f}s] instance: " +
                              tail.replace("\n", "\n  "), flush=True)
                    else:
                        print(f"[{time.time() - t0:.0f}s] waiting for receipt...", flush=True)
                    if any(ln.startswith("error:") for ln in tail.splitlines()):
                        print(f"[{time.time() - t0:.0f}s] instance reported an error; stopping poll")
                        break
                except Exception:
                    print(f"[{time.time() - t0:.0f}s] waiting for receipt (ssh retry)...", flush=True)
                time.sleep(20)
            print("=== /root/round_eval.json ===")
            print(result)
            if not result.startswith("{"):
                try:
                    print("=== round_eval_stdout.log (tail) ===")
                    print(ssh_exec(inst, "tail -30 /root/poc/round_eval_stdout.log 2>/dev/null"))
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
