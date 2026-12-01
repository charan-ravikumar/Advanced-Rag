"""H1: adaptive reranking and an int8 ONNX reranker against D and G. DEV split only; retrieval only, no LLM, no network.
Pre-registered in ``eval/PREREGISTRATION_h1.md``.

    export ADVRAG_STORE=chroma CHROMA_LOCAL_PATH="$HOME/.local/share/advrag/chroma_v2"
    python scripts/export_reranker_onnx.py
    python eval/run_h1.py quality                              # parity check, tau by 5-fold cross-fitting, D / G / G-adaptive / G-onnx
    python eval/run_h1.py latency --quality runs/eval/<run>    # 2 repeats, arms alternating
    python eval/run_h1.py decide --quality runs/eval/<run> --latency runs/measurements/<probe>

There is no option to evaluate the test split.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402

from eval.compare import (  # noqa: E402
    RESAMPLES,
    SEED,
    clustered_bootstrap,
    holm_significant,
    load_rows,
    metric_by_question,
    paper_by_question,
)
from eval.gold_spans import paragraph_index  # noqa: E402
from eval.run_retrieval_eval import (  # noqa: E402
    ARMS,
    CANDIDATE_K,
    DATASET_DIR,
    LATENCY_LABEL,
    TOP_K,
    Arm,
    _retrieve,
    build_real_components,
    evaluate_arm,
    hardware_info,
    library_versions,
    preregistration_info,
    summarize,
    write_run,
)
from rag.rerank_gate import AdaptiveGate, fused_margin  # noqa: E402

PREREG_FILE = ROOT / "eval" / "PREREGISTRATION_h1.md"
PREREG_HASH_FILE = ROOT / "eval" / "PREREGISTRATION_h1.sha256"
D, G = ARMS["D"], ARMS["G"]
ADAPTIVE = Arm("G-adaptive", "recursive", "hybrid", "rrf", 60, 1.0, 0.7, rerank=True, rerank_k=20)
ONNX = Arm("G-onnx", "recursive", "hybrid", "rrf", 60, 1.0, 0.7, rerank=True, rerank_k=20)
FOLDS = 5
TRIGGER_RATES = tuple(round(0.05 * i, 2) for i in range(1, 9))  # 0.05 ... 0.40
BUDGET_MS = 2000.0
NON_INFERIORITY = -0.015
LATENCY_SHARE = 0.40
GAIN_SHARE = 0.80
THREADS = 4
WARMUP = 5
PARITY_PAIRS, PARITY_TOLERANCE = 200, 1e-4
METRIC = "nDCG@10"


# ---- tau (pure) ------------------------------------------------------------------------------------------------------------

def paper_folds(papers: list[str], n: int = FOLDS, seed: int = SEED) -> dict[str, int]:
    order = sorted(set(papers))
    random.Random(seed).shuffle(order)
    return {p: i % n for i, p in enumerate(order)}


def choose_tau(train: list[str], margins: dict, d: dict, g: dict) -> float:
    """The candidate (margin quantile at a trigger rate up to 0.40) with the highest mean training nDCG@10; ties: the lower trigger rate.
    A question without a margin is never reranked."""
    values = np.array([margins[q] for q in train if margins[q] is not None], dtype=float)
    candidates = sorted({float(np.quantile(values, r, method="lower")) for r in TRIGGER_RATES})

    def score(tau: float) -> float:
        return float(np.mean([g[q] if margins[q] is not None and margins[q] <= tau else d[q] for q in train]))

    best = candidates[0]
    for tau in candidates[1:]:
        if score(tau) > score(best) + 1e-12:
            best = tau
    return best


# ---- shared setup ------------------------------------------------------------------------------------------------------------

def load_dev() -> tuple[list[dict], dict, dict]:
    golden_path, split_path, corpus_path = (DATASET_DIR / n for n in ("golden_set_v2.json", "split.json", "corpus.json"))
    import hashlib

    from eval.heldout import refuse_heldout_inputs

    refuse_heldout_inputs([golden_path, split_path, corpus_path])
    split = json.loads(split_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(golden_path.read_bytes()).hexdigest()
    if split.get("golden_set_sha256") != digest:
        raise SystemExit("REFUSED: split.json was made for a different golden set (sha256 mismatch).")
    by_id = {q["id"]: q for q in json.loads(golden_path.read_text(encoding="utf-8"))["questions"]}
    questions = [by_id[i] for i in sorted(split["dev"]) if by_id[i]["answerable"]]
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    paragraphs = {p: paragraph_index(p, corpus[p]) for p in {q["paper_id"] for q in questions}}
    return questions, paragraphs, {"golden_set_sha256": digest}


def build(onnx_dir: Path):
    import torch

    from config import cfg
    from rag.onnx_reranker import OnnxCrossEncoderReranker
    from rag.rerankers import CrossEncoderReranker

    torch.set_num_threads(THREADS)
    components, embedder = build_real_components({"recursive"}, backend="chroma")
    reranker = CrossEncoderReranker.from_config(cfg)
    onnx = OnnxCrossEncoderReranker(onnx_dir / "reranker_int8.onnx", reranker.name, reranker.revision, threads=THREADS)
    fp32 = OnnxCrossEncoderReranker(onnx_dir / "reranker_fp32.onnx", reranker.name, reranker.revision, threads=THREADS)
    return components["recursive"], embedder, reranker, onnx, fp32


def sibling(base, reranker=None, gate=None):
    from rag.retriever import Retriever

    return Retriever(base.store, base.embedder, base.lexical, reranker=reranker, cfg=base.cfg, rerank_gate=gate)


def parity(base, questions: list[dict], torch_reranker, fp32) -> dict:
    """The fp32 export against PyTorch logits on dev (question, passage) pairs."""
    import torch

    done, worst = 0, 0.0
    for q in questions:
        texts = [h.text for h in _retrieve(base, D, q["question"], [q["paper_id"]], TOP_K, CANDIDATE_K).hits][: PARITY_PAIRS - done]
        want = torch_reranker.model.predict([(q["question"], t) for t in texts], batch_size=16, show_progress_bar=False,
                                            activation_fn=torch.nn.Identity())
        got = fp32(q["question"], texts)
        worst = max([worst, *(abs(float(a) - b) for a, b in zip(want, got, strict=True))])
        done += len(texts)
        if done >= PARITY_PAIRS:
            break
    return {"pairs": done, "max_abs_difference": worst, "tolerance": PARITY_TOLERANCE, "passed": done >= PARITY_PAIRS and worst <= PARITY_TOLERANCE}


def base_config(experiment_part: str, extra: dict) -> dict:
    from utils.fingerprint import code_fingerprint

    prereg = preregistration_info(PREREG_FILE, PREREG_HASH_FILE)
    if not prereg or not prereg["recorded_sha256"]:
        raise SystemExit("REFUSED: the H1 pre-registration or its recorded sha256 is missing")
    return {"experiment": "H1", "part": experiment_part, "created_utc": datetime.now(timezone.utc).isoformat(), "split": "dev",
            "eval_mode": "paper", "preregistration": prereg, "code_fingerprint": code_fingerprint(), "threads": THREADS,
            "budget_ms": BUDGET_MS, "hardware": hardware_info(), "libraries": library_versions(), **extra}


# ---- quality ---------------------------------------------------------------------------------------------------------------

def run_quality(args) -> int:
    started = datetime.now(timezone.utc)
    questions, paragraphs, data = load_dev()
    comp, embedder, reranker, onnx, fp32 = build(Path(args.onnx_dir))
    base = comp["retriever"]
    check = parity(base, questions, reranker, fp32)
    print(f"parity: {check}")
    config = base_config("quality", {**data, "scored_questions": len(questions), "latency_label": LATENCY_LABEL, "parity": check,
                                     "stores": {"recursive": comp["info"]}, "embedder": {"name": embedder.name, "revision": embedder.revision}})
    kw = dict(eval_mode="paper", seed=args.seed, paragraphs=paragraphs)
    rows = evaluate_arm(D, base, comp["chunk_index"], questions, warmup=WARMUP, **kw)
    rows += evaluate_arm(G, sibling(base, reranker), comp["chunk_index"], questions, warmup=WARMUP, **kw)

    margins = {q["id"]: fused_margin([h.score for h in _retrieve(base, D, q["question"], [q["paper_id"]], TOP_K, CANDIDATE_K).hits])
               for q in questions}
    d, g = metric_by_question(rows, "D", METRIC), metric_by_question(rows, "G", METRIC)
    folds = paper_folds([q["paper_id"] for q in questions])
    gate = AdaptiveGate(0.0, BUDGET_MS)

    def observed(query, texts):
        import time

        t = time.perf_counter()
        out = reranker(query, texts)
        gate.observe((time.perf_counter() - t) * 1000)
        return out

    for q in questions[:WARMUP]:  # seed the budget's estimate of one rerank call
        _retrieve(sibling(base, observed), G, q["question"], [q["paper_id"]], TOP_K, CANDIDATE_K)
    taus = []
    for fold in range(FOLDS):
        train = [q["id"] for q in questions if folds[q["paper_id"]] != fold]
        held = [q for q in questions if folds[q["paper_id"]] == fold]
        gate.tau = choose_tau(train, margins, d, g)
        found = evaluate_arm(ADAPTIVE, sibling(base, observed, gate), comp["chunk_index"], held, warmup=0, **kw)
        for r in found:
            m = margins[r["question_id"]]
            r["gate"] = {"fold": fold, "tau": gate.tau, "margin": m, "reranked": r["retrieval_latency_ms"]["rerank"] > 0}
            r["gate"]["skipped_by"] = None if r["gate"]["reranked"] else ("budget" if m is not None and m <= gate.tau else "margin")
        taus.append({"fold": fold, "tau": gate.tau, "n_held_out": len(held)})
        rows += found
    arms = [D, G, ADAPTIVE]
    if check["passed"]:
        rows += evaluate_arm(ONNX, sibling(base, onnx), comp["chunk_index"], questions, warmup=WARMUP, **kw)
        arms.append(ONNX)

    adaptive = [r for r in rows if r["arm"] == ADAPTIVE.name]
    config |= {"folds": taus, "final_tau_all_dev": choose_tau([q["id"] for q in questions], margins, d, g),
               "arms": [a.name for a in arms], "reranker": reranker.describe(), "onnx": onnx.describe() if check["passed"] else None,
               "gate_counts": {"reranked": sum(r["gate"]["reranked"] for r in adaptive),
                               "skipped_by_margin": sum(r["gate"]["skipped_by"] == "margin" for r in adaptive),
                               "skipped_by_budget": sum(r["gate"]["skipped_by"] == "budget" for r in adaptive)}}
    summary = summarize(rows, arms, warmup=WARMUP, eval_mode="paper")
    run_dir = write_run(Path(args.out), config, rows, summary, started=started, split="dev", eval_mode="paper")
    print(f"gate: {config['gate_counts']}\nwrote {run_dir}")
    return 0


# ---- latency ----------------------------------------------------------------------------------------------------------------

def run_latency(args) -> int:
    started = datetime.now(timezone.utc)
    quality = Path(args.quality)
    taus = {r["question_id"]: r["gate"]["tau"] for r in load_rows(quality) if r["arm"] == ADAPTIVE.name}
    questions, _, data = load_dev()
    comp, _, reranker, onnx, _ = build(Path(args.onnx_dir))
    base = comp["retriever"]
    gate = AdaptiveGate(0.0, BUDGET_MS)
    arms = [(G, sibling(base, reranker)), (ADAPTIVE, sibling(base, reranker, gate)), (ONNX, sibling(base, onnx))]

    def call(arm, retriever, q):
        gate.tau = taus[q["id"]]
        lat = _retrieve(retriever, arm, q["question"], [q["paper_id"]], TOP_K, CANDIDATE_K).latency_ms
        if arm is ADAPTIVE and lat["rerank"] > 0:
            gate.observe(lat["rerank"])
        return lat

    order = list(questions)
    random.Random(args.seed).shuffle(order)
    for arm, retriever in arms:
        for q in order[:WARMUP]:
            if arm is ADAPTIVE:  # seed the budget estimate with real calls
                gate.observe(_retrieve(arms[0][1], G, q["question"], [q["paper_id"]], TOP_K, CANDIDATE_K).latency_ms["rerank"])
            else:
                call(arm, retriever, q)
    rows = []
    for repeat in (1, 2):
        for i, q in enumerate(order):
            for arm, retriever in arms[i % len(arms):] + arms[:i % len(arms)]:
                rows.append({"repeat": repeat, "question_id": q["id"], "arm": arm.name, "latency_ms": call(arm, retriever, q)})
        print(f"repeat {repeat} done")
    summary = {}
    for repeat in (1, 2):
        for arm, _ in arms:
            r = [x["latency_ms"] for x in rows if x["repeat"] == repeat and x["arm"] == arm.name]
            summary.setdefault(str(repeat), {})[arm.name] = {
                "n": len(r), "reranked": sum(x["rerank"] > 0 for x in r), "mean_rerank_ms": float(np.mean([x["rerank"] for x in r])),
                **{f"{s}_p{p}_ms": float(np.percentile([x[s] for x in r], p)) for s in ("rerank", "total") for p in (50, 95)}}
    config = base_config("latency", {**data, "quality_run": quality.name, "warmup": WARMUP, "onnx": onnx.describe()})
    run_dir = Path(args.measure_out) / f"h1_latency_{started.strftime('%Y%m%dT%H%M%SZ')}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run_dir / "per_request.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2) + f"\nwrote {run_dir}")
    return 0


# ---- decision (pure) --------------------------------------------------------------------------------------------------------

PAIRS = (("G-adaptive", "G"), ("G-adaptive", "D"), ("G-onnx", "G"), ("D", "G"))


def decide(rows: list[dict], latency: dict) -> dict:
    """``latency``: arm -> repeat 1 summary. Sections 3 and 4 of the pre-registration."""
    papers = paper_by_question(rows)
    present = {r["arm"] for r in rows}
    comparisons = {}
    for x, y in PAIRS:
        if x not in present:
            continue
        mx, my = metric_by_question(rows, x, METRIC), metric_by_question(rows, y, METRIC)
        if set(mx) != set(my):
            raise ValueError(f"arms {x} and {y} were not scored on the same questions")
        ids = sorted(mx)
        res = clustered_bootstrap([mx[i] - my[i] for i in ids], [papers[i] for i in ids], RESAMPLES, SEED)
        comparisons[f"{x} - {y}"] = {**res, "mean_x": float(np.mean([mx[i] for i in ids])), "mean_y": float(np.mean([my[i] for i in ids]))}
    for c, flag in zip(comparisons.values(), holm_significant([c["p_value"] for c in comparisons.values()]), strict=True):
        c["holm_significant"] = flag
    g_ms = latency["G"]["mean_rerank_ms"]
    share = latency["G-adaptive"]["mean_rerank_ms"] / g_ms
    to_g, to_d = comparisons["G-adaptive - G"], comparisons["G-adaptive - D"]
    conditions = {"non_inferior_to_G": to_g["ci_low"] > NON_INFERIORITY, "latency_share_at_most_40pct": share <= LATENCY_SHARE,
                  "above_D": to_d["ci_low"] > 0}
    gain = -comparisons["D - G"]["mean_diff"]
    retained = to_d["mean_diff"] / gain if gain > 0 else None
    hypothesis = "not testable (G - D <= 0)" if retained is None else (
        "supported" if retained >= GAIN_SHARE and conditions["latency_share_at_most_40pct"] else "not supported")
    onnx = None
    if "G-onnx - G" in comparisons:
        onnx = {"non_inferior_to_G": comparisons["G-onnx - G"]["ci_low"] > NON_INFERIORITY,
                "faster_rerank": latency["G-onnx"]["mean_rerank_ms"] < g_ms}
    return {"metric": METRIC, "comparisons": comparisons, "added_latency_share": share, "conditions": conditions,
            "adopt_adaptive": all(conditions.values()), "retained_gain": retained, "hypothesis": hypothesis,
            "onnx_conditions": onnx, "adopt_onnx": bool(onnx) and all(onnx.values())}


def run_decide(args) -> int:
    quality, probe = Path(args.quality), Path(args.latency)
    configs = [json.loads((p / "config.json").read_text(encoding="utf-8")) for p in (quality, probe)]
    if configs[1]["quality_run"] != quality.name or any((c["experiment"], c["split"]) != ("H1", "dev") for c in configs):
        raise SystemExit("REFUSED: these are not a matching H1 quality run and latency probe")
    if len({(c["code_fingerprint"], c["preregistration"]["sha256_original_text"]) for c in configs}) != 1:
        raise SystemExit("REFUSED: the two runs differ in code fingerprint or pre-registration")
    result = decide(load_rows(quality), json.loads((probe / "summary.json").read_text(encoding="utf-8"))["1"])
    result |= {"quality_run": quality.name, "latency_run": probe.name, "code_fingerprint": configs[0]["code_fingerprint"]}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.analysis_out) / f"{stamp}_{result['code_fingerprint'][:8]}_h1_decision"
    out.mkdir(parents=True)
    (out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2) + f"\nwrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name, fn in (("quality", run_quality), ("latency", run_latency), ("decide", run_decide)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--onnx-dir", default=str(Path.home() / ".local" / "share" / "advrag" / "reranker_onnx"))
        p.add_argument("--out", default=str(ROOT / "runs" / "eval"))
        p.add_argument("--measure-out", default=str(ROOT / "runs" / "measurements"))
        p.add_argument("--analysis-out", default=str(ROOT / "runs" / "analysis"))
        if name != "quality":
            p.add_argument("--quality", required=True)
        if name == "decide":
            p.add_argument("--latency", required=True)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
