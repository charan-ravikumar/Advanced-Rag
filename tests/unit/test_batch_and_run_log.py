"""Batched AI_COMPLETE (rag_core/snowflake_sql.py::MicroBatcher), the run log and the label sheet. Fake transport: no network."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from eval import label_sheet
from eval.run_log import RunLog, push_scores
from rag_core.errors import ProviderError
from rag_core.snowflake_sql import MicroBatcher, SqlApi, ai_complete_batch_body

BASE, TOKEN = "https://a-b.snowflakecomputing.com", "token-value"


class Reply:
    def __init__(self, status, payload):
        self.status_code, self._payload = status, payload

    def json(self):
        return self._payload


class Http:
    """Answers a batch statement with one row per prompt, split into two result partitions."""

    def __init__(self, fail=0):
        self.posts, self.gets, self.fail, self.later = [], [], fail, []

    def post(self, path, json=None, timeout=None):
        self.posts.append(json)
        if len(self.posts) <= self.fail:
            return Reply(429, {"message": f"slow down {TOKEN}"})
        prompts = __import__("json").loads(json["bindings"]["2"]["value"])
        rows = [[str(i), None if p == "null" else p.upper()] for i, p in enumerate(prompts)]
        half = (len(rows) + 1) // 2
        self.later = rows[half:]
        return Reply(200, {"statementHandle": "h", "data": rows[:half], "resultSetMetaData": {"partitionInfo": [{}, {}] if self.later else [{}]}})

    def get(self, path, timeout=None):
        self.gets.append(path)
        return Reply(200, {"data": self.later})


def batcher(http, **kw):
    api = SqlApi(BASE, TOKEN, client_factory=lambda b, h: http, query_tag="advrag-eval/t")
    log = RunLog("advrag-eval/t")
    return MicroBatcher(api, window_s=0.05, on_statement=log.statement, **kw), log


def test_concurrent_requests_share_a_statement_and_each_gets_its_own_row_across_partitions():
    http = Http()
    b, log = batcher(http, max_batch=10)
    with ThreadPoolExecutor(6) as pool:
        out = list(pool.map(lambda p: b.complete("m", p, {"max_tokens": 5}, None), ["a", "b", "c", "d", "null", "f"]))
    b.close()
    assert out == ["A", "B", "C", "D", None, "F"] and len(http.posts) < 6
    assert all(p["parameters"] == {"query_tag": "advrag-eval/t"} and "FLATTEN" in p["statement"] for p in http.posts)
    assert sum(s["rows"] for s in log.statements) == 6 and sum(s["null_rows"] for s in log.statements) == 1
    assert http.gets and all("partition=1" in g for g in http.gets)


def test_different_models_or_schemas_never_share_a_statement():
    http = Http()
    b, _ = batcher(http, max_batch=10)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda a: b.complete(a[0], "p", {}, a[1]), [("m1", None), ("m2", None), ("m1", {"type": "object"})]))
    b.close()
    assert len(http.posts) == 3


def test_a_failed_statement_raises_a_scrubbed_error_in_every_waiting_caller():
    b, log = batcher(Http(fail=1), max_batch=2)

    def call(p):
        try:
            return b.complete("m", p, {}, None)
        except ProviderError as exc:
            return exc

    with ThreadPoolExecutor(2) as pool:
        out = list(pool.map(call, ["a", "b"]))
    b.close()
    assert all(isinstance(e, ProviderError) and e.kind == "rate_limit" and TOKEN not in str(e) for e in out)
    assert log.statements[0]["error"] and TOKEN not in json.dumps(log.statements)


def test_a_closed_batcher_refuses_work_and_the_batch_body_binds_the_prompts():
    b, _ = batcher(Http())
    b.close()
    with pytest.raises(ProviderError):
        b.complete("m", "p", {}, None)
    body = ai_complete_batch_body("m", ["secret prompt"], {}, None, timeout_s=10)
    assert "secret prompt" not in body["statement"] and json.loads(body["bindings"]["2"]["value"]) == ["secret prompt"]


def test_the_run_log_writes_totals_and_extends_the_checksums(tmp_path):
    log = RunLog("tag")
    log.statement({"model": "m", "rows": 2, "seconds": 1.0, "statement_handle": "h", "null_rows": 0, "error": None, "error_kind": None})
    (tmp_path / "SHA256SUMS").write_text("x  y\n", encoding="utf-8")
    rows = [{"arm": "B1_short", "prompt_tokens": 10, "completion_tokens": 2, "cost_usd": 0.5, "judge": None, "errors": [], "finish_reason": "stop"}]
    log.write(tmp_path, rows, {"cost_usd": {"total": 0.5}})
    report = json.loads((tmp_path / "observability.json").read_text(encoding="utf-8"))
    assert report["by_model"]["m"]["rows"] == 2 and report["by_arm"]["B1_short"]["generator_cost_usd"] == 0.5
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 1 and len((tmp_path / "SHA256SUMS").read_text().splitlines()) == 3


def test_scores_are_sent_for_traced_rows_only_and_a_broken_client_never_raises():
    sent = []

    class Client:
        def create_score(self, **kw):
            sent.append(kw)

        def flush(self):
            raise RuntimeError("down")

    rows = [{"trace_id": "t", "arm": "B1_short", "metrics": {"AnswerF1": 0.5, "YesNoAccuracy": None}}, {"trace_id": None, "metrics": {"AnswerF1": 1.0}}]
    assert push_scores(rows, None, client_factory=Client) == {"traced_answers": 1, "scores_sent": 1, "scores_failed": 0}
    assert sent[0]["trace_id"] == "t" and sent[0]["value"] == 0.5
    assert push_scores(rows, None, client_factory=lambda: (_ for _ in ()).throw(RuntimeError()))["client"] == "unavailable"


def rows_for_labels():
    out = []
    for i in range(30):
        out.append({"question_id": f"q{i:02}", "arm": "B1_short", "baseline": "B1", "mode": "short", "answerable": True, "question": "Q?", "short_answer": "a",
                    "judge": {"verdict": "correct"}})
        out.append({"question_id": f"q{i:02}", "arm": "B1_long", "baseline": "B1", "mode": "long", "answerable": True, "question": "Q?",
                    "used_sources": [{"label": "S1", "text": "t"}], "claims": [{"text": "c"}], "judge": {"claims": [{"claim": 1, "supported": False}]}})
    return out


def test_the_label_sheet_hides_the_verdicts_and_scores_agreement_and_kappa(tmp_path):
    references = {f"q{i:02}": ["a"] for i in range(30)}
    assert label_sheet.make(rows_for_labels(), references, tmp_path) == 40
    sheet = (tmp_path / "sheet.csv").read_text(encoding="utf-8")
    key = json.loads((tmp_path / "key.json").read_text(encoding="utf-8"))
    assert "judge_label" not in sheet and sum(k["kind"] == "support" for k in key.values()) == 20
    with pytest.raises(SystemExit, match="exists"):
        label_sheet.make(rows_for_labels(), references, tmp_path)
    import csv

    with open(tmp_path / "sheet.csv", encoding="utf-8", newline="") as f:
        table = list(csv.DictReader(f))
    for row in table:
        row["human_label"] = "correct" if row["kind"] == "correctness" else ("yes" if int(row["item"]) % 2 else "no")
    with open(tmp_path / "sheet.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=label_sheet.COLUMNS)
        w.writeheader()
        w.writerows(table)
    result = label_sheet.score(tmp_path)
    assert result["correctness"]["agreement"] == 1.0 and result["correctness"]["cohen_kappa"] is None
    assert result["support"]["agreement"] == 0.5 and result["support"]["cohen_kappa"] == 0.0
