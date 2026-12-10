# Runbook: the Qdrant Cloud cluster

One free cluster (1 GB RAM, 0.5 vCPU, 4 GB disk, shared). Credentials: `QDRANT_CLUSTER_ENDPOINT` and `QDRANT_API_KEY`, in `.env` locally and as
GitHub Actions secrets. Never print or commit them.

## Collections

| Collection | Papers | Vectors | Built by |
|---|---|---|---|
| `rag_dev200_recursive_minilm` | the 200 evaluation papers | MiniLM, 384 | `--target dev200_minilm` |
| `rag_dev200_recursive_qwen3` | the 200 evaluation papers | Qwen3 on Cloudflare, 1024 | `--target dev200_qwen3` |
| `rag_traindev_recursive_minilm` | Qasper train + dev (1,169) | MiniLM, 384 | `--target full_minilm` |
| `rag_traindev_recursive_qwen3` | Qasper train + dev (1,169) | Qwen3 on Cloudflare, 1024 | `--target full_qwen3` |

The app serves `store.qdrant.serving` (`dev281_arctic_headers`, the frozen collection; vectors from Snowflake Cortex). `ADVRAG_SERVING` names another collection ([deploy_streamlit.md](deploy_streamlit.md)).
Collections `rag_dev200_recursive_minilm`, `dev281_arctic_raw`, `dev281_minilm_raw` and `test416_minilm_raw` are retired (deleted on 2026-12-10 by the owner's instruction). `test416_frozen` holds the 416 papers of Qasper's OFFICIAL TEST set (frozen configuration, built by `scripts/build_test416.py` for the single final run; kept by the owner's instruction); the Qwen3 and `full_*` rows below no longer exist in the cluster. Every point carries `embed_model`, and the app refuses a collection whose model is not its own. `--stamp-only` records
the model and the size on a collection built without them.

Names and settings: `store.qdrant` in `config.yaml`. The official Qasper test papers are never uploaded (CLAUDE.md rule 28).

## Keep-alive

`.github/workflows/qdrant-ping.yml` runs `scripts/qdrant_ping.py` every 2 days: a real vector search on every collection (and the demo's
`/v1/ready` when the `DEMO_URL` secret is set). It fails if the cluster cannot be reached, a required collection is missing or a search returns
nothing.

- GitHub can disable scheduled workflows in a repository without recent activity. If the repository goes quiet, open the Actions tab and re-enable
  the workflow.
- Run it by hand: `gh workflow run qdrant-ping.yml`, then `gh run list --workflow qdrant-ping.yml`.
- Add the demo check: `gh secret set DEMO_URL` (and `ADVRAG_API_TOKEN` if the demo needs a token).
- Qdrant's documentation says a free cluster is suspended after one week "without use". It does not say whether a search every 2 days counts;
  after the first quiet week, check the console.

## The cluster is suspended

Source: <https://qdrant.tech/documentation/cloud-pricing-payments/#reactivate-a-suspended-cluster> (read 2026-11-30). A free cluster is
suspended after one week without use and deleted three weeks after the suspension notice if not reactivated. A suspended cluster cannot serve
requests; its data is kept until deletion. A deleted cluster cannot be recovered.

1. Open the [Qdrant Cloud Console](https://cloud.qdrant.io/), open the cluster and select **Reactivate your cluster** (or **Reactivate** in the
   cluster list).
2. When it is running, run the ping: `gh workflow run qdrant-ping.yml`.
3. Check why the keep-alive did not prevent it (failed or disabled workflow).

## The cluster is deleted: rebuild

1. Create a new free cluster in the console, create an API key, and update `QDRANT_CLUSTER_ENDPOINT` and `QDRANT_API_KEY` in `.env` and in the
   GitHub secrets (`gh secret set <NAME>`, paste the value at the prompt).
2. Rebuild. Every command is idempotent: it writes only what is missing, never clears a collection, and refuses one with another layout.

```bash
# the evaluation collection: copies the vectors of the local Chroma store (the one H7 compared)
CHROMA_LOCAL_PATH="$HOME/.local/share/advrag/chroma_v2" python scripts/build_qdrant.py --target dev200_minilm
# without that local store: chunk and embed the corpus again
python scripts/build_qdrant.py --target dev200_minilm --from-source

python scripts/build_qdrant.py --target full_minilm          # MiniLM runs on the machine that runs the command
python scripts/build_qdrant.py --target full_qwen3 --dry-run # tokens and Cloudflare neurons, sends nothing
python scripts/build_qdrant.py --target full_qwen3           # exit code 3: allowance used up, run it again after it resets
```

3. Each run writes `runs/ingest_qdrant/<target>_<UTC>/manifest.json` (counts, verification, server memory). Add it with
   `python scripts/runs_index.py`.

Sources: `eval/datasets/qasper_dev/corpus.json` (in the repository) and the public Qasper train+dev archive, downloaded into memory and checked
against the sha256 pinned in `scripts/build_qdrant.py`. A rebuild with `--from-source` embeds again, so MiniLM vectors can differ in the last
digits from the copied ones.

## Cloudflare allowance (Qwen3)

10,000 neurons a day free; `@cf/qwen/qwen3-embedding-0.6b` costs 1,075 neurons per million input tokens
(<https://developers.cloudflare.com/workers-ai/platform/pricing/>, read 2026-11-30). A build stops with exit code 3 when Cloudflare refuses;
finished papers stay in Qdrant, and the next run continues with the rest. Query embedding at serving or evaluation time uses the same allowance.

The 2026-11-30 `full_qwen3` build was not refused, although its own estimate (11,728 neurons, `runs/ingest_qdrant/full_qwen3_20261130T193732694478Z`) is above the daily
allowance and other Qwen3 calls ran the same day. The cause is not known. Before the next large build, check the usage and the plan in the
Cloudflare dashboard: on a paid plan, usage above the allowance is billed.

## Memory

Read the figures in the newest manifest (`server.memory_bytes`) before adding a collection. If memory is tight: set
`store.qdrant.int8_quantization: true` (applies to collections created afterwards; originals then stay on disk). Payloads are already on disk.
Changing or dropping an existing collection is a manual, deliberate step in the console: no script does it.
