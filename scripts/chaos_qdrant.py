"""Chaos run for the "Qdrant unreachable" alert: real searches of the real Qdrant client against a closed local port, for some minutes.

    python scripts/chaos_qdrant.py --minutes 5      # then: python scripts/grafana_apply.py status

Nothing reaches Qdrant Cloud. Exports the dependency metrics over OTLP like the API server does (needs OTEL_EXPORTER_OTLP_ENDPOINT).
It makes the alert fire only while no other process reports successful Qdrant calls.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

UNREACHABLE = "http://127.0.0.1:1"  # a local address, so db.qdrant accepts it; nothing listens there


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--every", type=float, default=5.0, help="seconds between searches")
    args = ap.parse_args(argv)
    from db.qdrant import QdrantStore, build_qdrant_client
    from rag_core import metrics
    from rag_core.env import load_env

    load_env()
    if not metrics.configure(interval_s=15.0):
        raise SystemExit("no OTLP endpoint: set OTEL_EXPORTER_OTLP_ENDPOINT")
    store = QdrantStore(build_qdrant_client(UNREACHABLE, "unused", timeout=2), "chaos", attempts=1)
    failed, end = 0, time.monotonic() + args.minutes * 60
    print(f"started {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    try:
        while time.monotonic() < end:
            try:
                store.query([0.0, 1.0], k=1)
            except Exception:  # noqa: BLE001: the failure is the point
                failed += 1
            time.sleep(args.every)
    finally:
        metrics.shutdown()
    print(f"ended {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}: {failed} failed searches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
