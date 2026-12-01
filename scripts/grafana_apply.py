"""Create or update the committed dashboard and alert rules in a Grafana stack, and read the rules' state.

    python scripts/grafana_apply.py apply     # folder, dashboard, rule group (observability/grafana/*.json)
    python scripts/grafana_apply.py status    # each rule's state (inactive, pending, firing)

Needs GRAFANA_URL (https://<stack>.grafana.net) and GRAFANA_SERVICE_ACCOUNT_TOKEN (a service account with the Editor role), from the
environment or ``.env``. Only https ``*.grafana.net`` is accepted, so the token cannot be sent elsewhere. Values are never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FILES = ROOT / "observability" / "grafana"
VARIABLES = ("GRAFANA_URL", "GRAFANA_SERVICE_ACCOUNT_TOKEN")


def check_url(url: str) -> str:
    parts = urlsplit(url.strip())
    host = parts.hostname or ""
    if parts.scheme != "https" or not host.endswith(".grafana.net") or parts.username:
        raise SystemExit("REFUSED: GRAFANA_URL must be an https://<stack>.grafana.net address")
    return f"https://{host}"


def _checked(reply, what: str, also: tuple[int, ...] = ()):
    if reply.status_code >= 300 and reply.status_code not in also:
        raise SystemExit(f"{what} failed: HTTP {reply.status_code}: {reply.text[:300]}")
    return reply


def ruler_group(group: dict, uids: dict[str, str]) -> dict:
    """``alerts.json`` as the ruler API takes it. A rule that exists (same title) keeps its uid, so applying again updates it; Grafana
    gives a new rule its uid."""
    rules = []
    for r in group["rules"]:
        alert = {"title": r["title"], "condition": r["condition"], "data": r["data"], "no_data_state": r["noDataState"],
                 "exec_err_state": r["execErrState"]}
        if r["title"] in uids:
            alert["uid"] = uids[r["title"]]
        rules.append({"for": r["for"], "labels": r["labels"], "annotations": r["annotations"], "grafana_alert": alert})
    return {"name": group["title"], "interval": f"{group['interval']}s", "rules": rules}


def apply(client) -> None:
    dashboard = json.loads((FILES / "dashboard.json").read_text(encoding="utf-8"))
    group = json.loads((FILES / "alerts.json").read_text(encoding="utf-8"))
    folder = group["folderUid"]
    _checked(client.post("/api/folders", json={"uid": folder, "title": "Advanced RAG"}), "creating the folder", also=(409, 412))  # exists
    _checked(client.post("/api/dashboards/db", json={"dashboard": dashboard, "folderUid": folder, "overwrite": True}), "saving the dashboard")
    # The ruler API (the one the Grafana UI uses): an Editor may write it; the provisioning API needs further permissions.
    path = f"/api/ruler/grafana/api/v1/rules/{folder}"
    found = _checked(client.get(path), "reading the existing alert rules", also=(404,))
    saved = [] if found.status_code == 404 else [r for groups in found.json().values() for g in groups for r in g["rules"]]
    uids = {r["grafana_alert"]["title"]: r["grafana_alert"]["uid"] for r in saved}
    _checked(client.post(path, json=ruler_group(group, uids)), "saving the alert rules")
    print(f"applied: dashboard {dashboard['uid']}, {len(group['rules'])} alert rules")


def status(client) -> list[tuple[str, str]]:
    data = _checked(client.get("/api/prometheus/grafana/api/v1/rules"), "reading the rules").json()
    found = [(r["name"], r["state"]) for g in data["data"]["groups"] if g["name"] == "advrag" for r in g["rules"]]
    for name, state in found:
        print(f"{state:10} {name}")
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["apply", "status"])
    args = ap.parse_args(argv)
    import httpx

    from rag_core.env import load_env

    load_env(names=VARIABLES)
    missing = [n for n in VARIABLES if not os.environ.get(n)]
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)}")
    with httpx.Client(base_url=check_url(os.environ["GRAFANA_URL"]), timeout=30,
                      headers={"Authorization": f"Bearer {os.environ['GRAFANA_SERVICE_ACCOUNT_TOKEN']}"}) as client:
        {"apply": apply, "status": status}[args.command](client)
    return 0


if __name__ == "__main__":
    sys.exit(main())
