"""Local plumbing test: presigned-style delta URLs -> evaluator -> verdicts.

Serves fixture delta files over local HTTP (standing in for R2/B2 presigned
GETs), boots vast-evaluator-poc/evaluator_server.py in fixture mode, scores a batch with one
good delta, one poison delta, and one whose sha256 lies, then applies the
real coordinator-side rule (solo_check.judge_paired) to the returned windows.

Run: python vast-evaluator-poc/test_poc_local.py
"""
import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from solo_check import judge_paired  # noqa: E402


def _post(url: str, obj: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(obj).encode(),
                                   headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="vastpoc-"))
    deltas = {"good": {"effect": -0.02}, "poison": {"effect": 0.5}}
    for name, obj in deltas.items():
        (tmp / f"{name}.json").write_text(json.dumps(obj))
    (tmp / "corrupt.json").write_text(json.dumps({"effect": -0.02}))

    files = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(tmp)))
    threading.Thread(target=files.serve_forever, daemon=True).start()
    fport = files.server_address[1]

    def url(name: str, lie: bool = False) -> tuple[str, str]:
        raw = (tmp / f"{name}.json").read_bytes()
        sha = hashlib.sha256(b"wrong" if lie else raw).hexdigest()
        return f"http://127.0.0.1:{fport}/{name}.json", sha

    ev = subprocess.Popen(
        [sys.executable, str(Path(__file__).parent / "evaluator_server.py"),
         "--fixture", "--port", "7411"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                with urllib.request.urlopen("http://127.0.0.1:7411/health", timeout=2) as r:
                    if json.load(r)["ok"]:
                        break
            except Exception:
                time.sleep(0.2)

        windows = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16],
                   [17, 18, 19, 20], [21, 22, 23, 24], [25, 26, 27, 28], [29, 30, 31, 32]]
        items = []
        for name, lie in (("good", False), ("poison", False), ("corrupt", True)):
            u, sha = url(name, lie)
            items.append({"delta_id": name, "url": u, "sha256": sha})
        resp = _post("http://127.0.0.1:7411/score/batch",
                     {"windows": windows, "items": items})
        print("mode:", resp["mode"])
        by_id = {r["delta_id"]: r for r in resp["results"]}
        assert by_id["corrupt"].get("error") == "sha256_mismatch", by_id["corrupt"]
        for name in ("good", "poison"):
            accepted, mean_delta, margin = judge_paired(
                resp["base_windows"], by_id[name]["windows"])
            print(f"{name}: mean_delta={mean_delta:+.4f} margin={margin:.4f} accepted={accepted}")
        assert judge_paired(resp["base_windows"], by_id["good"]["windows"])[0] is True
        assert judge_paired(resp["base_windows"], by_id["poison"]["windows"])[0] is False
        print("PASS: good delta accepted, poison rejected, corrupt-sha rejected pre-scoring")
    finally:
        ev.terminate()
        files.shutdown()


if __name__ == "__main__":
    main()
