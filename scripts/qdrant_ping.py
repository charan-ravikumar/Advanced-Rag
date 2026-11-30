"""Keep the free Qdrant cluster active and prove it still answers: a real vector search on every collection, then the demo's ``/v1/ready``.

    python scripts/qdrant_ping.py --require rag_dev200_recursive_minilm

Standard library only (the scheduled GitHub Actions job installs nothing). Reads ``QDRANT_CLUSTER_ENDPOINT`` and ``QDRANT_API_KEY`` from the
environment and never prints them. Exit code 1, with a GitHub error annotation, when the cluster cannot be reached, has no collection, lacks a
``--require``d one, a search fails or returns no hit, or the demo is not ready. Without ``DEMO_URL`` the demo check is skipped with a visible
warning. ``ADVRAG_API_TOKEN`` is sent to the demo if set."""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from urllib.parse import quote, urlsplit

CLOUD_SUFFIX = ".cloud.qdrant.io"
DENSE = "dense"


class PingError(RuntimeError):
    """One check failed. The message never holds a URL or a key."""


def tls_context() -> ssl.SSLContext:
    """The system's root certificates; certifi's when it is installed (python.org builds for macOS ship without any)."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def http_json(method: str, url: str, headers: dict, body: dict | None = None, timeout: float = 60) -> dict:
    request = urllib.request.Request(url, method=method, headers={"Content-Type": "application/json", "User-Agent": "keepalive/1.0", **headers},
                                     data=None if body is None else json.dumps(body).encode("utf-8"))
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=tls_context()) as reply:  # noqa: S310: scheme checked by the caller
            return json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raise PingError(f"HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        raise PingError(f"request failed ({type(exc).__name__})") from None


def https_base(url: str, suffix: str = "") -> str:
    url = url.strip().rstrip("/")
    parts = urlsplit(url if "://" in url else "https://" + url)
    if parts.scheme != "https" or not (parts.hostname or "").endswith(suffix) or parts.username:
        raise PingError(f"the URL must be https{' on *' + suffix if suffix else ''}")
    return parts.geturl()


def fixed_vector(size: int) -> list[float]:
    return [1.0] + [0.0] * (size - 1)


def ping_qdrant(base: str, key: str, required: list[str], request: Callable = http_json) -> list[str]:
    """One line per searched collection; raises ``PingError`` on the first failure."""
    headers = {"api-key": key}
    names = sorted(c["name"] for c in request("GET", f"{base}/collections", headers)["result"]["collections"])
    if not names:
        raise PingError("the cluster has no collection (was it deleted? see docs/runbook_qdrant.md)")
    missing = sorted(set(required) - set(names))
    if missing:
        raise PingError(f"missing collections: {', '.join(missing)} (see docs/runbook_qdrant.md)")
    lines = []
    for name in names:
        path = f"{base}/collections/{quote(name, safe='')}"
        size = request("GET", path, headers)["result"]["config"]["params"]["vectors"][DENSE]["size"]
        reply = request("POST", f"{path}/points/query", headers, {"query": fixed_vector(size), "using": DENSE, "limit": 3, "with_payload": False})
        hits = len(reply["result"]["points"])
        if hits == 0:
            raise PingError(f"collection {name}: the search returned no hit")
        lines.append(f"{name}: {hits} hits")
    return lines


def ping_demo(url: str, token: str | None, request: Callable = http_json) -> str:
    reply = request("GET", f"{https_base(url)}/v1/ready", {"Authorization": f"Bearer {token}"} if token else {})
    if reply.get("ready") is False or reply.get("status") == "not_ready":
        raise PingError("the demo answered but is not ready")
    return "demo /v1/ready: ok"


def main(argv: list[str] | None = None, env: dict | None = None, request: Callable = http_json) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--require", action="append", default=[], help="a collection that must exist (repeatable)")
    args = ap.parse_args(argv)
    env = dict(os.environ) if env is None else env
    failed = False
    try:
        url, key = env.get("QDRANT_CLUSTER_ENDPOINT", ""), env.get("QDRANT_API_KEY", "").strip()
        if not url or not key:
            raise PingError("QDRANT_CLUSTER_ENDPOINT and QDRANT_API_KEY must be set")
        for line in ping_qdrant(https_base(url, CLOUD_SUFFIX), key, args.require, request):
            print(line)
    except (PingError, KeyError, TypeError) as exc:
        print(f"::error title=Qdrant keep-alive failed::{exc if isinstance(exc, PingError) else 'unexpected reply shape'}")
        failed = True
    demo = env.get("DEMO_URL", "").strip()
    if not demo:
        print("::warning title=Demo not checked::DEMO_URL is not set, so /v1/ready was not called")
    else:
        try:
            print(ping_demo(demo, env.get("ADVRAG_API_TOKEN") or None, request))
        except PingError as exc:
            print(f"::error title=Demo not ready::{exc}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
