"""Invalid-reply and quote-mismatch rates of the long (structured) answers of saved baseline runs. Reads run folders only: no model, no network.

    python scripts/measure_citations.py runs/gen/<run> [runs/gen/<run> ...]

A quote is compared with the text of the source it cites, as saved with the row, three ways:
* exact: the quote is a substring of the source text, character for character;
* unescaped: the same after undoing the prompt's HTML escaping of the quote;
* verified: the rule of the code (``rag_core.claims.locate_quote``): unescaped, whitespace collapsed, case-sensitive, at least 3 words.
An invalid reply is a long row with the error invalid_output, truncated or answer_too_long. Saved rows hold no raw reply text, and calls that
the gateway retried inside one answer show only as that answer's attempts. Writes runs/measurements/citation_checks_<UTC>/.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.baseline_metrics import ratio_interval  # noqa: E402
from rag_core.claims import is_placeholder, locate_quote  # noqa: E402

INVALID = {"invalid_output", "truncated", "answer_too_long"}


def checks(quote: str, source: str) -> dict[str, bool]:
    return {"exact": bool(quote) and quote in source, "unescaped": bool(quote) and html.unescape(quote) in source,
            "verified": locate_quote(quote, source) is not None}


def measure(rows: list[dict]) -> dict:
    """The rates over the long rows of ``rows``. Intervals: bootstrap over papers."""
    long_rows = [r for r in rows if r["mode"] == "long"]
    if not long_rows:
        raise ValueError("no long-mode rows")
    papers = [r["paper_id"] for r in long_rows]
    invalid = [(float(bool(INVALID & set(r["errors"]))), 1.0) for r in long_rows]
    found: dict[str, list[tuple[float, float]]] = {k: [] for k in ("exact", "unescaped", "verified")}
    placeholders = unknown_label = disagree = 0
    for r in long_rows:
        sources = {s["label"]: s["text"] for s in r["used_sources"]}
        bad, total = {k: 0 for k in found}, 0
        for claim in r["claims"]:
            placeholders += is_placeholder(claim)
            for cite in claim["citations"]:
                total += 1
                unknown_label += cite["source"] not in sources
                got = checks(cite["quote"], sources.get(cite["source"], ""))
                disagree += got["verified"] != cite["verified"]
                for k, ok in got.items():
                    bad[k] += not ok
        for k in found:
            found[k].append((float(bad[k]), float(total)))
    return {"long_answers": len(long_rows), "abstained": sum(r["abstained"] for r in long_rows),
            "answers_with_more_than_one_attempt": sum((r.get("attempts") or 1) > 1 for r in long_rows) if "attempts" in long_rows[0] else None,
            "invalid_reply_rate": ratio_interval(invalid, papers), "invalid_replies": int(sum(n for n, _ in invalid)),
            "claims": sum(len(r["claims"]) for r in long_rows), "placeholder_claims": placeholders,
            "placeholder_only_answers": sum(bool(r["claims"]) and all(is_placeholder(c) for c in r["claims"]) for r in long_rows),
            "citations": int(sum(t for _, t in found["verified"])), "unknown_source_labels": unknown_label,
            "quote_mismatch": {k: {"count": int(sum(n for n, _ in v)), **ratio_interval(v, papers)} for k, v in found.items()},
            "verified_differs_from_saved_flag": disagree}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "runs" / "measurements"))
    args = ap.parse_args(argv)
    from utils.fingerprint import code_fingerprint

    result, inputs = {}, []
    for run in map(Path, args.runs):
        raw = (run / "per_question.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if config.get("split") != "dev":
            raise SystemExit(f"REFUSED: {run.name} is not a dev run")
        inputs.append({"run": run.name, "per_question_sha256": hashlib.sha256(raw).hexdigest(), "claims_schema_version": config["claims_schema_version"],
                       "cache_tag": config["cache_tag"], "from_cache_rows": sum(r["from_cache"] for r in rows), "rows": len(rows)})
        long_rows = [r for r in rows if r["mode"] == "long"]
        result[run.name] = {"all": measure(long_rows),
                            "by_baseline": {b: measure([r for r in long_rows if r["baseline"] == b]) for b in sorted({r["baseline"] for r in long_rows})}}
    started = datetime.now(timezone.utc)
    out = Path(args.out) / f"citation_checks_{started.strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True)
    config = {"created_utc": started.isoformat(), "label": "DEV/EXPLORATORY", "split": "dev", "code_fingerprint": code_fingerprint(), "inputs": inputs}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, r in result.items():
        a = r["all"]
        print(name, json.dumps({k: v for k, v in a.items()}))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
