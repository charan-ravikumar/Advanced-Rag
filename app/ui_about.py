"""The About tab: architecture (a Graphviz diagram), the key decisions INCLUDING the negative results, limitations, privacy, attribution and the versions of what is running.
Numbers in the decisions are filled from ``app_data/results.json`` at run time (none is typed here); with no artifact the sentences simply say less."""

from __future__ import annotations

import streamlit as st

ARCHITECTURE = """
digraph G {
  rankdir=LR; bgcolor="transparent"; fontcolor="#8b98a9"; fontname="Helvetica";
  node [shape=box, style="rounded,filled", fillcolor="#0e131a", color="#2a3646", fontcolor="#e6edf3", fontname="Helvetica", fontsize=11];
  edge [color="#4b5b70", fontcolor="#8b98a9", fontname="Helvetica", fontsize=9];
  subgraph cluster_offline { label="offline (run by scripts)"; style=dashed; color="#2a3646"; fontsize=10;
    ingest [label="Ingest\\n(Qasper papers)"]; chunk [label="Chunk\\n(offsets kept)"]; evalrun [label="Evaluation runs\\n(retrieval, generation, RAGAS)", fillcolor="#17142a", color="#a78bfa"];
    ingest -> chunk; }
  subgraph cluster_index { label="served index (Qdrant Cloud)"; style=dashed; color="#2a3646"; fontsize=10;
    vec [label="Qdrant vectors\\n(Arctic via Snowflake Cortex)"]; fts [label="Qdrant sparse vectors\\n(lexical BM25)"]; }
  chunk -> vec; chunk -> fts;
  q [label="Question\\n(validated, guarded)", fillcolor="#0d221d", color="#34d399"];
  retrieve [label="Retrieve\\n(vector + lexical,\\nplus a HyDE passage)"]; fuse [label="Fuse\\n(RRF)"]; ctx [label="Context\\n(top passages, labelled S1..)"];
  llm [label="Claude on Snowflake\\n(language model)", fillcolor="#0a2229", color="#22d3ee"]; ans [label="Validated answer\\n(structured claims,\\nquotes checked,\\nabstain / degrade)", fillcolor="#0d221d", color="#34d399"];
  q -> retrieve; vec -> retrieve; fts -> retrieve; retrieve -> fuse -> ctx -> llm -> ans;
  lf [label="Langfuse\\n(OpenTelemetry traces,\\nprompts, feedback)", fillcolor="#231d0c", color="#fbbf24"]; art [label="app_data/results.json\\n(Evaluation tab)", fillcolor="#17142a", color="#a78bfa"];
  ans -> lf [style=dotted, label="side channel"]; lf -> ctx [style=dotted, label="prompt text", constraint=false];
  evalrun -> art [style=dotted, label="saved runs"];
}
"""

LIMITATIONS = (
    "Text evidence only: tables and figures are not indexed, so questions whose answer is in a table are not served well.",
    "The published retrieval numbers were measured on a local Chroma and SQLite FTS5 index, not on the Qdrant index that is served, and with 10 passages where this app uses 5; the served system was not evaluated on the test split.",
    "The \"test split\" is a held-out slice of the Qasper dev set made by this project, not Qasper's official test set.",
    "Search needs the Qdrant Cloud cluster and Snowflake Cortex: when either cannot be reached, nothing can be retrieved or answered.",
    "The served system is the configuration frozen by the pre-registered rule of 2026-12-09 (Arctic embeddings via Snowflake Cortex, section headers in the index, a HyDE query transform). It was measured once on Qasper's official test set (the first section of the Evaluation tab); the tab's other sections were measured with older configurations (MiniLM embeddings, no query transform).",
    "English NLP papers from one dataset (Qasper). The system has not been tried on other domains or languages.",
    "Answers are not streamed: the whole answer arrives at once, and a daily budget applies (see the sidebar).",
    "Searching all papers is much weaker than searching one paper (see the Evaluation tab).",
    "A single-user demo: one process, one machine, in-memory answer cache and rate limits that reset on restart; it runs as one process and is not built for heavy load.",
    "The model can still be wrong or follow an instruction hidden in a passage; delimiters and a system rule reduce that risk, they do not remove it.",
)

PRIVACY = (
    "Your question is sent to Snowflake, which runs every model of this app: it turns the question into an embedding (Arctic), writes a short hypothetical passage used to search (Claude Haiku), and, with the retrieved public paper passages, generates the answer (Claude).",
    "The embedding and the search terms of your question are sent to Qdrant Cloud, which holds the public paper passages, to find the relevant ones.",
    "Traces are sent to Langfuse in **masked** form: a shortened question and answer with links, e-mail addresses and long numbers removed, and no passage text. "
    "Optional feedback comments are masked the same way.",
    "**Do not enter private or confidential data.** This is a demo over public research papers.",
)


SERVED_DECISION = ("**The served configuration was chosen by a pre-registered rule, then frozen:** Arctic embeddings through Snowflake Cortex, a \"paper title | section\" header on every "
                   "indexed passage, and a HyDE query transform (a short hypothetical passage written by Claude Haiku is searched together with the question). Each step was adopted only if its "
                   "paired interval on the development split was above zero; no model runs inside the API process, so the host needs no model files.")


def decisions(results: dict | None) -> list[str]:
    """The key decisions, with numbers read from the artifact. Negative results are stated plainly."""
    out = []
    test = (results or {}).get("retrieval_test")
    cmp_ = {c["pair"]: c for c in (test or {}).get("comparisons", [])}
    ci = lambda c: f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]"  # noqa: E731
    out.append("**Hybrid retrieval (vector + lexical, fused by reciprocal rank fusion) with recursive chunks was frozen before the test split was run**, chosen as the simplest "
               "configuration among those not distinguishable from the best on the development split.")
    if "A vs D" in cmp_:
        c = cmp_["A vs D"]
        out.append(f"**Vector-only search was slightly worse than the frozen hybrid:** nDCG@10 difference {c['diff']:+.3f}, 95% interval {ci(c)}; "
                   f"{'the interval excludes zero' if c['ci_excludes_zero'] else 'the interval includes zero'} (per-question bootstrap, no correction for the three comparisons). This is a small effect.")
    if "F vs D" in cmp_:
        c = cmp_["F vs D"]
        out.append(f"**Negative result: semantic chunking did not beat recursive chunking.** Difference {c['diff']:+.3f}, 95% interval {ci(c)}, "
                   f"{'excluding zero' if c['ci_excludes_zero'] else 'including zero'}; the simpler recursive chunker was kept.")
    if "D vs G" in cmp_:
        c = cmp_["D vs G"]
        out.append(f"**The reranker helps but is off by default:** nDCG@10 {-c['diff']:+.3f} with a 95% interval of [{-c['ci_high']:+.3f}, {-c['ci_low']:+.3f}] "
                   f"({'excluding zero' if c['ci_excludes_zero'] else 'including zero'}), at a large latency cost on this machine's CPU (see the sidebar and the Evaluation tab).")
    out.append("**Negative result: the served index is on Qdrant Cloud although it was not shown to be as good.** In a pre-registered comparison on the development split it was "
               "slightly worse on nDCG@10 than the local Chroma + SQLite FTS5 index that the published retrieval numbers were measured on; it was chosen so that nothing has to be stored locally. "
               "Its size and embedding model are checked at start-up.")
    out.append(SERVED_DECISION)
    out.append("**Answers are validated, not trusted:** the model must fill a JSON schema (claims, each with the passages it relies on and a word-for-word quote from each); "
               "the code checks every cited passage against the ones that were sent and looks every quote up in its passage; the model may abstain; if the "
               "provider fails the app shows the retrieved passages instead of an error. A quote that is found shows the words are there, not that the passage supports the claim.")
    out.append("**Prompts live in Langfuse with a validated local fallback**, and every answer records which prompt version produced it.")
    if (results or {}).get("generation"):
        out.append("**Generation results are exploratory:** measured on the development split against baselines, with an uncalibrated judge; they are shown for transparency, not as a claim.")
    return out


def _fingerprint() -> str | None:
    try:
        from utils.fingerprint import code_fingerprint

        return code_fingerprint()
    except Exception:  # noqa: BLE001
        return None


@st.cache_resource(show_spinner=False)
def code_fingerprint_of_this_app() -> str | None:
    """sha256 over every .py and .yaml file of the project (a live measurement; see ``utils/fingerprint.py``)."""
    return _fingerprint()


def render_system_check(res) -> None:
    st.markdown("#### System check")
    for c in res.selfcheck.checks:
        icon = "✅" if c.ok else ("❌" if c.fatal else "⚠️")
        st.markdown(f"{icon} **{c.name}**: {c.detail}")
    st.caption("Keys are checked for presence only; their values are never read into the page.")


def render_versions(res) -> None:
    v = res.version_info
    st.markdown("#### What is running")
    if not v:
        st.caption("The index is not open, so there is no version information.")
        return
    rows = [f"- **Index:** {v['chunk_count']} chunks · version `{v['index_version']}` · ingest manifest `{v.get('manifest')}`"
            + (f" (sha256 `{v['manifest_sha256'][:16]}`)" if v.get("manifest_sha256") else ""),
            f"- **Embedding model:** {v['embedder']['name']} @ `{v['embedder']['revision'][:12]}`",
            f"- **Query transform:** {v.get('query_transform') or 'none'}",
            f"- **Generator:** {v['generator']['model']}" + (f" at reasoning effort {v['generator']['reasoning_effort']}" if v["generator"].get("reasoning_effort") else ""),
            f"- **Prompt version:** `{v['prompt_version']}` (prompt mode: {v['prompt_mode']})",
            f"- **Retrieval:** {v['retrieval']['mode']} / {v['retrieval']['fusion']} (k {v['retrieval']['rrf_k']}, weights {v['retrieval']['vector_weight']:g} / {v['retrieval']['lexical_weight']:g}), "
            f"{v['retrieval']['top_k']} passages to the model",
            f"- **Streamlit:** {st.__version__}"]
    fp = code_fingerprint_of_this_app()
    if fp:
        rows.append(f"- **Code fingerprint of this running app:** `{fp[:16]}`")
    st.markdown("\n".join(rows))


def render_about(res) -> None:
    arts = res.artifacts
    st.subheader("About")
    st.markdown("This app answers questions about NLP research papers from the Qasper dataset. It retrieves passages with a hybrid search and asks a language "
                "model to answer **only from them**, with citations. It is a demo built to be inspected: the Evaluation tab shows what was measured and, as importantly, what was not.")
    st.markdown("#### Architecture")
    st.graphviz_chart(ARCHITECTURE, width="stretch")
    st.markdown("#### Limitations")
    for item in LIMITATIONS:
        st.markdown(f"- {item}")
    st.markdown("#### Privacy")
    for item in PRIVACY:
        st.markdown(f"- {item}")
    st.markdown("#### Data attribution")
    src = arts.source or {}
    if src.get("license"):
        st.markdown(f"The papers and questions come from the **Qasper** dataset ({src['license']}). [{src.get('link', '')}]({src.get('link', '')})")
    else:
        st.markdown("The papers and questions come from the **Qasper** dataset (Dasigi et al.). The license information is not available (no papers artifact).")
    with st.expander("Technical details"):
        st.markdown("#### Key decisions")
        for item in decisions(arts.results):
            st.markdown(f"- {item}")
        render_versions(res)
        render_system_check(res)
