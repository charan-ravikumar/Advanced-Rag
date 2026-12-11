# Deploy on Streamlit Community Cloud

The host runs one script, `app/cloud_app.py`. It starts the API as a second process on `127.0.0.1:8000` (not reachable from outside) and runs
the ordinary page, which calls it. The hosted copy embeds questions, rewrites them (HyDE) and answers through **Snowflake Cortex**, and searches `dev281_arctic_headers`,
the collection arm R4 of `eval/final_freeze.json` was measured on. It needs no model file and no PyTorch: `app/requirements.txt` is what the host installs.
Secrets: the Qdrant and Snowflake names only. `/v1/ready` reports Cortex reachability.

## Create the app

1. At <https://share.streamlit.io>, sign in with GitHub and choose **Create app**.
2. Repository `charan-ravikumar/Advanced-Rag`, branch `main`, **Main file path** `app/cloud_app.py`.
3. **Advanced settings**: Python **3.13**. Paste the secrets below with your own values, then deploy.

```toml
APP_ACCESS_CODE = ""                 # set one: without it anyone with the link spends your Snowflake credits
SNOWFLAKE_ACCOUNT_URL = ""
SNOWFLAKE_PAT = ""
SNOWFLAKE_WAREHOUSE = ""             # optional: otherwise the user's default warehouse
QDRANT_CLUSTER_ENDPOINT = ""
QDRANT_API_KEY = ""
```

Optional: `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` (tracing). Enter secrets only in the host's settings, never in the
repository.

## Check it

Open the app, ask an example question, and open **About**: the system check must be green and the embedding model must name `snowflake-arctic-embed-l-v2.0`.

## Limits

- The app sleeps after a period without visitors; waking it takes a while.
- Saved thumbs, the answer cache, the rate limits and the daily answer cap are lost on every restart. The cap is `app.daily_request_cap`.
- The reranker is unavailable (no model).
- If Snowflake Cortex cannot embed a question (an outage, or an inactive or out-of-credit account), that search uses keywords only and the answer says so.
  At startup the embedder warm-up check fails instead and the app serves nothing until it passes: fix the account, then press **Check again** or reboot.
- Snowflake must accept connections from the host; if its network policy restricts addresses, answers fail and the passages are still shown.
- The API is private to the app, so the keep-alive cannot check its `/v1/ready`; leave `DEMO_URL` unset. It still searches the served collection, which keeps the Qdrant cluster awake.
- Secrets are read when the API process starts: after changing one, reboot the app.

## Run the same thing locally

```bash
python -m venv /tmp/hosted && /tmp/hosted/bin/pip install -r app/requirements.txt
/tmp/hosted/bin/python -m streamlit run app/cloud_app.py
```
