#!/usr/bin/env bash
# Smoke test of the compose stack with NO secret, NO model and NO index: start the API and the UI from the image alone and prove what the serving design promises.
#   * the API answers /v1/health, and /v1/ready says "not ready" and names the Snowflake / Qdrant checks that failed (nothing local is checked or needed);
#   * no container mounts a HuggingFace cache (/models);
#   * the API process has not imported torch, transformers, sentence-transformers or chromadb: no local model can be loaded;
#   * the UI is up.
# Needs the image advrag:local. Contacts no external service. It uses its OWN compose project (and volume), so a developer's (project "advrag") is never touched.
set -euo pipefail
cd "$(dirname "$0")/.."

export API_PORT="${SMOKE_API_PORT:-18000}" UI_PORT="${SMOKE_UI_PORT:-18501}"
compose() { docker compose -p advrag-smoke --env-file /dev/null "$@"; }
cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then compose logs --no-color --tail 100 || true; fi
  compose --profile tools down -v >/dev/null 2>&1 || true   # removes only the advrag-smoke volume created here
  exit "$status"
}
trap cleanup EXIT

compose up -d --no-build --wait --wait-timeout 300
curl -fsS "http://127.0.0.1:${API_PORT}/v1/health"; echo

# /v1/ready is 503 without keys: the body lists every check, and the failed ones are Snowflake's, not a model cache
status=$(curl -sS -o /tmp/advrag_ready.json -w '%{http_code}' "http://127.0.0.1:${API_PORT}/v1/ready")
cat /tmp/advrag_ready.json; echo
[ "$status" = "503" ] || { echo "expected 503 without keys, got $status"; exit 1; }
python3 - <<'PY'
import json, sys
body = json.load(open("/tmp/advrag_ready.json"))
failed = {c["name"] for c in body["checks"] if not c["ok"]}
names = " ".join(c["name"] for c in body["checks"]).lower()
if body["ready"] is not False or "Snowflake Cortex reachable" not in failed:
    sys.exit(f"unexpected readiness: {body}")
if any(word in names for word in ("embedding model in the local cache", "cloudflare", "reranker")):
    sys.exit("a local-model check is still reported")
PY

# no HuggingFace cache is mounted into the API or the UI
for service in api ui; do
  mounts=$(docker inspect -f '{{range .Mounts}}{{.Destination}} {{end}}' "$(compose ps -q "$service")")
  case "$mounts" in *"/models"*) echo "$service mounts a HuggingFace cache: $mounts"; exit 1 ;; esac
done

# the API process loads no local model library
compose exec -T api python -c "import sys, api.main; bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'transformers', 'sentence_transformers', 'chromadb')); print('local model libraries imported:', bad); sys.exit(1 if bad else 0)"

curl -fsS "http://127.0.0.1:${UI_PORT}/_stcore/health"; echo
echo "smoke test passed"
