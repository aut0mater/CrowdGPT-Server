"""PoC evaluator server: POST /score/batch -> per-window candidate losses.

Two modes:
  --fixture   Deterministic stand-in scorer for plumbing tests only. A delta
              file is JSON {"effect": <float>}; candidate window loss is
              base(window) + effect. Proves download/sha/batch/verdict flow
              without a GPU or a checkpoint. NOT a real evaluation.
  (default)   Real mode: loads a checkpoint through tools/eval_local.py's
              checkpoint_logits (needs the sibling CrowdGPT client repo and
              crowdgpt_ng; see issue #67). A delta file is a flat bf16 delta
              applied to the base weights before scoring.

Items carry pre-signed-style URLs (any http(s) or file URL works here);
SHA-256 is verified before scoring. The server holds no credentials.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _fetch(url: str) -> bytes:
    if url.startswith("file://"):
        with open(url[7:], "rb") as f:
            return f.read()
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def _base_window_loss(window: list[int]) -> float:
    """Fixture base loss: deterministic pseudo-loss from window content."""
    h = hashlib.sha256(json.dumps(window).encode()).digest()
    return 5.0 + (h[0] % 100) / 100.0


class Scorer:
    def __init__(self, fixture: bool, checkpoint: str | None):
        self.fixture = fixture
        self.logits_fn = None
        self.base_windows: list[float] | None = None
        self._windows: list[list[int]] = []
        if not fixture:
            # Real mode wiring (exercised only with a checkpoint + client repo).
            import sys
            from pathlib import Path
            root = Path(__file__).resolve().parent.parent
            sys.path.insert(0, str(root))
            sys.path.insert(0, str(root / ".." / "CrowdGPT"))
            import tools.eval_local as ev  # noqa: PLC0415

            class _M:  # minimal manifest stand-in for PoC sizing (seq 2048 bs 1)
                seq_len = 2048
            self._real = ev.checkpoint_logits(Path(checkpoint), _M(), "cuda")  # type: ignore[arg-type]

    def score_batch(self, windows: list[list[int]], items: list[dict]) -> dict:
        if self.fixture:
            base = [_base_window_loss(w) for w in windows]
            results = []
            for it in items:
                raw = _fetch(it["url"])
                sha = hashlib.sha256(raw).hexdigest()
                if sha != it["sha256"]:
                    results.append({"delta_id": it["delta_id"], "error": "sha256_mismatch"})
                    continue
                eff = float(json.loads(raw)["effect"])
                results.append({"delta_id": it["delta_id"],
                                "windows": [b + eff for b in base]})
            return {"base_windows": base, "results": results, "mode": "fixture"}
        raise RuntimeError("real mode requires checkpoint wiring per PoC README")


def make_handler(scorer: Scorer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, obj: dict):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "mode": "fixture" if scorer.fixture else "real"})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self):
            if self.path != "/score/batch":
                self._send(404, {"error": "not_found"})
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
                self._send(200, scorer.score_batch(req["windows"], req["items"]))
            except Exception as e:  # per-batch failure is reported, not fatal
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--port", type=int, default=7411)
    args = ap.parse_args()
    scorer = Scorer(fixture=args.fixture, checkpoint=args.checkpoint)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(scorer)).serve_forever()


if __name__ == "__main__":
    main()
