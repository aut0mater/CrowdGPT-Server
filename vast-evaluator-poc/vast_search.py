"""Live Vast.ai offer search (unauthenticated) — vendor-agnostic by design.

Usage:
    python vast-evaluator-poc/vast_search.py [--type bid|on-demand] [--limit 10]

Selection policy (see docs/VAST_EVALUATOR_DESIGN.md): no gpu_name filter.
Capability (gpu_ram), host reliability, and bandwidth price first;
performance-per-dollar (`dlperf_per_dphtotal`) is only a tiebreaker, because
at our scale session overhead and ingress bytes dominate compute time.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request

BUNDLES_URL = "https://console.vast.ai/api/v0/bundles/"


def search_offers(*, rental_type: str = "bid", limit: int = 10,
                  min_ram_mb: int = 8000, min_reliability: float = 0.99,
                  max_inet_down_cost: float = 0.01,
                  min_cpu_ghz: float = 3.0, min_cpu_cores_eff: float = 8,
                  min_inet_down_mbps: int = 1000) -> list[dict]:
    """Return rentable offers sorted by deep-learning perf per total $/hr.

    The CPU floors (`cpu_ghz`, `cpu_cores_effective`) bias away from
    2016-era low-end hosts (e.g. E5-2680 v4) that made the CPU-bound
    scorer crawl despite fast GPUs (run4, 2026-12-14); the `inet_down`
    floor bounds weight-download time. Note ``cpu_ghz`` is the turbo
    rating, so the GHz floor alone does not exclude E5s (which turbo to
    ~3.3 GHz); on its primary path the driver additionally filters them
    client-side by ``cpu_name``, falling back to all eligible offers
    when none clears its dlperf floor.
    """
    query = {
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "num_gpus": {"eq": 1},
        "gpu_ram": {"gte": min_ram_mb},
        "cpu_ghz": {"gte": min_cpu_ghz},
        "cpu_cores_effective": {"gte": min_cpu_cores_eff},
        "reliability": {"gt": min_reliability},
        "inet_down": {"gte": min_inet_down_mbps},
        "inet_down_cost": {"lt": max_inet_down_cost},
        "direct_port_count": {"gte": 1},
        "order": [["dlperf_per_dphtotal", "desc"]],
        "type": rental_type,
        "limit": limit,
    }
    req = urllib.request.Request(
        BUNDLES_URL, data=json.dumps(query).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r).get("offers", [])


def _api_key() -> str | None:
    key = os.environ.get("VASTAI_API_KEY") or os.environ.get("VAST_API_KEY")
    if key:
        return key
    path = os.environ.get("VAST_API_KEY_FILE", ".vast_api_key")
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip() or None
    except OSError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--type", default="bid", choices=("bid", "on-demand", "reserved"))
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--json", action="store_true", help="raw JSON output")
    args = ap.parse_args()

    offers = search_offers(rental_type=args.type, limit=args.limit)
    print(f"api_key_configured: {bool(_api_key())}")  # never prints the key itself
    if args.json:
        print(json.dumps(offers, indent=2))
        return
    print(f"{len(offers)} offers (type={args.type})")
    for o in offers:
        print(
            f"  id={o.get('id')} {o.get('gpu_name')} arch={o.get('gpu_arch')} "
            f"dph_total=${o.get('dph_total'):.4f}/hr "
            f"min_bid=${o.get('min_bid')}/hr "
            f"ram={o.get('gpu_ram')}MB dlperf={o.get('dlperf'):.1f} "
            f"rel={o.get('reliability'):.4f} "
            f"down=${o.get('inet_down_cost')}/GB up=${o.get('inet_up_cost')}/GB "
            f"storage=${o.get('storage_cost')}/GB-mo {o.get('geolocation')}"
        )


if __name__ == "__main__":
    main()
