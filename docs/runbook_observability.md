# Runbook: metrics, traces and alerts in Grafana Cloud

## What is sent
- **Metrics** (`rag_core/metrics.py`), once a minute, by the API server only, and only when `OTEL_EXPORTER_OTLP_ENDPOINT` is set.
- **Traces**: the existing spans, with every text attribute, status message and session id removed (`rag_core/otel_tracing.py::without_text`).
  Subject to `tracing.sample_rate` and `tracing.daily_request_cap` (150 requests a day). Langfuse keeps receiving the masked traces.
- No question, passage, answer or key.

## Variables
`OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_HEADERS`, `OTEL_EXPORTER_OTLP_PROTOCOL` (`http/protobuf`), `OTEL_SERVICE_NAME`:
copied from the stack's OpenTelemetry setup page. To create dashboards and alerts also: `GRAFANA_URL` (`https://<stack>.grafana.net`) and
`GRAFANA_SERVICE_ACCOUNT_TOKEN` (Administration, Service accounts; role Editor).

## Free plan limits
Read from https://grafana.com/pricing/ on 2026-12-01: 10,000 active metric series, 50 GB of traces and 50 GB of logs a month, 14 days
retention, 3 monthly active users. The page did not state an alert-rule limit or what happens above a limit. The series this app creates have
not been followed over time: check the stack's cardinality page.

## Dashboard and alerts
    python scripts/grafana_apply.py apply
    python scripts/grafana_apply.py status
`apply` uses the ruler API, which an Editor may write. Right after the folder is first created, Grafana can answer 403 until the new
permissions take effect: wait a minute and run it again.

Files: `observability/grafana/dashboard.json`, `alerts.json` (data source `grafanacloud-prom`). Edit the files and apply again; edits made in the
UI are overwritten. Notifications go to the stack's default notification policy: check its contact point.

| Alert | Fires when |
|---|---|
| High p95 answer latency | p95 of `/v1/ask` and `/v1/answer` above 15 s for 5 minutes |
| High error ratio | over 5% of answers degraded or incomplete (10-minute window, for 5 minutes) |
| Model provider errors | more than 2 failed model attempts in 10 minutes |
| Qdrant unreachable | Qdrant calls failed and none succeeded in 5 minutes, for 1 minute. Needs traffic: an idle app raises nothing |
| Daily model spend | estimated spend above 8 USD in 24 hours (80% of an **assumed** 10 USD; set your own in `alerts.json`) |

The thresholds are design defaults, not tuned. **Cost** is tokens times `generation.prices` (`scripts/fetch_prices.py`). It leaves out truncated
or failed calls and warehouse compute, so billed spend is higher; keep Snowflake's own budget controls.

## Chaos run
    python scripts/chaos_qdrant.py --minutes 5
    python scripts/grafana_apply.py status          # expect "firing  Qdrant unreachable"

## Load run for the dashboard screenshot
Start the API, then `scripts/load_test.py` (see its help; retrieval only, no model call), and screenshot the "Advanced RAG" dashboard over that
time range (`/render/d/advrag-overview` with the token returns a PNG). Let a chaos run finish first: successful Qdrant calls resolve its alert.

## Seen working (2026-12-01)
- `runs/measurements/alert_chaos_20261201T180651Z`: "Qdrant unreachable" firing during a chaos run.
- `runs/measurements/dashboard_load_20261201T181446Z/dashboard.png`: the dashboard over a load run (`runs/load/20261201T180732Z_76ff7318_grafana`).

The other four alerts have not been seen firing. A route `other` is any request to a path the API does not have.
