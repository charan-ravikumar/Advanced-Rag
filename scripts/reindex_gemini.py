"""Reindex the corpus into the Postgres store with Gemini Embedding 2 vectors, within the API quota.

    python scripts/reindex_gemini.py --dry-run     # projected requests and time; sends nothing, needs no key and no database
    python scripts/reindex_gemini.py               # embed what is missing, then write every fully embedded paper to Postgres

The chunks are the same as the MiniLM recursive store (same chunker, same chunk ids); only the vectors differ. They go to their own
tables (``rag_<strategy>_gemini<dims>``). Resumable: vectors are cached on disk by text hash as each batch arrives. When the daily
quota runs out the script writes the finished papers to Postgres, saves its progress and exits with code 3: run it again after the
quota resets (midnight Pacific). Nothing is ever deleted from another collection.

Exit codes: 0 complete, 3 stopped (quota or API failure; rerun to resume), 1 verification failed.
Sends the corpus text (public Qasper papers) to the Gemini API. The key is read from GEMINI_API_KEY (the environment, or .env through
rag_core.env) and is never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"

DEFAULT_CORPUS = "eval/datasets/qasper_dev/corpus.json"  # public Qasper text; the only corpus this script can send


def chunk_corpus(corpus: dict, strategy: str, embedder) -> dict[str, list[str]]:
    """doc_id -> chunk texts, exactly as ingestion will produce them."""
    from rag.chunk_adapter import adapt_document, qasper_to_document

    return {doc_id: [c.text for c in adapt_document(qasper_to_document(doc_id, paper), doc_id, strategy, embedder=embedder).chunks]
            for doc_id, paper in corpus.items()}


def embedded_documents(gemini, texts_by_doc: dict[str, list[str]]) -> list[str]:
    """The papers whose every chunk is in the cache."""
    return [d for d, texts in texts_by_doc.items() if not gemini.pending([gemini.format_document(t) for t in texts])]


def duration(seconds: float) -> str:
    minutes, s = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    return (f"{days}d " if days else "") + f"{hours}h {minutes:02d}m {s:02d}s"


def dry_run_report(gemini, sent: list[str], docs: int, now: float) -> str:
    from rag.gemini_embedder import batch_cap, project
    from rag.rate_limit import PACIFIC

    todo = gemini.pending(sent)
    limiter = gemini.limiter
    kwargs = {"requests_per_minute": limiter.rpm, "tokens_per_minute": limiter.tpm, "requests_per_day": limiter.rpd,
              "working_fraction": 1.0}
    state = limiter.snapshot()
    lines = [f"DRY RUN: nothing is sent. model={gemini.name} dims={gemini.dims}",
             f"papers={docs} chunks={len(sent)} distinct={len(set(sent))} already cached={len(set(sent)) - len(todo)} to embed={len(todo)}",
             f"estimated tokens to send (a high estimate): {sum(k for _, k in todo):,}",
             f"working limits: {limiter.rpm} requests/min, {limiter.tpm:,} tokens/min, {limiter.rpd} requests/day; "
             f"used today (Pacific {state['day']}): {state['day_requests']}"]
    for count_each in (gemini.count_each_input, not gemini.count_each_input):
        max_inputs = batch_cap(gemini.configured_max_inputs, limiter.rpm, count_each)
        p = project(todo, limiter_kwargs=kwargs, state=state, now=now, target_tokens=gemini.target_tokens, max_inputs=max_inputs,
                    count_each_input=count_each)
        label = "each TEXT counts as one request" if count_each else "each HTTP CALL counts as one request"
        configured = " (configured)" if count_each == gemini.count_each_input else " (for comparison only)"
        lines += ["", f"if {label}{configured}:",
                  f"  HTTP calls {p['http_calls']}, quota requests {p['quota_requests']}, runs needed {len(p['sessions'])} (one per Pacific day)",
                  f"  sending time {duration(p['active_seconds'])} in total (waits for the minute limits; reply time not included)"]
        if p["sessions"]:
            first = p["sessions"][0]
            finish = datetime.fromtimestamp(p["finish_epoch"], PACIFIC)
            lines.append(f"  first run: {first['inputs']} texts in {duration(first['seconds'])}; last text no earlier than "
                         f"{finish.strftime('%Y-%m-%d %H:%M %Z')} ({duration(p['finish_epoch'] - now)} from now)")
    return "\n".join(lines)


def read_progress(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))["sessions"]
    except (OSError, ValueError, KeyError):
        return []


def main(argv=None) -> int:
    from config import cfg
    from db.store import STRATEGIES

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="print the projected requests and time, then exit")
    ap.add_argument("--strategy", default="recursive", choices=STRATEGIES)
    ap.add_argument("--limit-docs", type=int, default=None)
    args = ap.parse_args(argv)

    from rag.embedders import SentenceTransformerEmbedder
    from rag.gemini_embedder import KEY_VARIABLE, GeminiEmbedder
    from rag.rate_limit import QuotaExhausted

    corpus_path = ROOT / DEFAULT_CORPUS
    full_corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    corpus = dict(list(full_corpus.items())[: args.limit_docs]) if args.limit_docs else full_corpus
    chunker_embedder = SentenceTransformerEmbedder.from_config(cfg)  # decides the chunks (local model, no network)
    gemini = GeminiEmbedder.from_config(cfg, log=lambda m: print(f"  {m}", flush=True))
    texts_by_doc = chunk_corpus(corpus, args.strategy, chunker_embedder)
    sent = [gemini.format_document(t) for texts in texts_by_doc.values() for t in texts]

    if args.dry_run:
        print(dry_run_report(gemini, sent, len(corpus), time.time()))
        return 0

    from db.postgres import build_postgres_store, describe_dsn
    from rag.ingestion import IngestConfigMismatch, VerificationError, file_sha256, ingest_corpus
    from rag_core.env import load_env, present
    from utils.fingerprint import code_fingerprint

    load_env(names=(KEY_VARIABLE,))
    if not present(KEY_VARIABLE)[KEY_VARIABLE]:
        print(f"REFUSED: {KEY_VARIABLE} is not set (environment or .env)", file=sys.stderr)
        return 2
    print(dry_run_report(gemini, sent, len(corpus), time.time()).replace("DRY RUN: nothing is sent.", "PLAN:"), flush=True)
    store, lexical = build_postgres_store(cfg, args.strategy, dims=gemini.dims, variant=f"gemini{gemini.dims}")
    progress_path = gemini.cache.path.parent / f"reindex_{store.name}.json"

    started = datetime.now(timezone.utc)
    t0 = time.monotonic()
    stopped = None
    last = [0.0]

    def report(done: int, total: int) -> None:
        if done == total or time.monotonic() - last[0] >= 30:
            last[0] = time.monotonic()
            print(f"  embedded {done}/{total} missing texts ({duration(time.monotonic() - t0)})", flush=True)

    try:
        try:
            gemini.embed_missing(sent, progress=report)
        except QuotaExhausted as exc:
            stopped = str(exc)
        except KeyboardInterrupt:
            stopped = "interrupted"
        embed_s = time.monotonic() - t0
        ready = embedded_documents(gemini, texts_by_doc)
        stored = store.doc_ids()
        subset = {d: p for d, p in full_corpus.items() if d in stored or d in ready}
        manifest_path = None
        if subset:
            gemini.offline = True  # writing to Postgres must not send anything
            manifest = ingest_corpus(subset, args.strategy, store, chunker_embedder, cfg, lexical=lexical, vector_embedder=gemini,
                                     corpus_path=DEFAULT_CORPUS, dataset_sha256=file_sha256(corpus_path),
                                     code_fingerprint=code_fingerprint(), store_location=describe_dsn(store.pool.dsn),
                                     run_root=ROOT / "runs" / "ingest_pg", log=lambda m: print(m, flush=True))
            manifest_path = Path(manifest["manifest_path"])
            store.analyze()
            lexical.analyze()
    except (IngestConfigMismatch, VerificationError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        store.pool.close()

    missing = len(gemini.pending(sent))
    session = {"started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
               "embedding_s": round(embed_s, 1), "total_s": round(time.monotonic() - t0, 1), "stopped": stopped,
               "texts_still_missing": missing, "papers_in_postgres": len(subset), "papers_total": len(corpus), "api": gemini.stats()}
    sessions = read_progress(progress_path) + [session]
    progress_path.write_text(json.dumps({"collection": store.name, "sessions": sessions}, indent=2), encoding="utf-8")
    if manifest_path is not None:  # the manifest holds the whole history: how long the reindex really took
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        data["reindex"] = {"complete": missing == 0 and len(subset) == len(corpus), "sessions": sessions,
                           "sending_s_all_sessions": round(sum(s["embedding_s"] for s in sessions), 1),
                           "working_limits": {"requests_per_minute": gemini.limiter.rpm, "tokens_per_minute": gemini.limiter.tpm,
                                              "requests_per_day": gemini.limiter.rpd}}
        manifest_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"manifest: {manifest_path.relative_to(ROOT)}")
    print(json.dumps(session, indent=2))
    if missing:
        print(f"STOPPED: {stopped}\n{missing} texts are still to embed. Run this script again to resume.", file=sys.stderr)
        return 3
    print("COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
