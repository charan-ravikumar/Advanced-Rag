"""LIVE Snowflake smoke test (optional; costs a few tokens; prints no numbers meant for docs).

    python scripts/smoke_snowflake.py [--no-judge]

Needs SNOWFLAKE_ACCOUNT_URL and SNOWFLAKE_PAT (environment or .env). Sends one made-up public sentence: no project data. Prints booleans,
token counts and, on failure, the scrubbed error. Never prints a credential or the account URL."""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--provider", help="a gateway provider name (default: the first configured one)")
    args = parser.parse_args(argv)
    import logging

    from rag_core.env import load_env, present

    logging.getLogger("httpx").setLevel(logging.WARNING)  # request URLs contain the account identifier
    load_env()
    have = present("SNOWFLAKE_ACCOUNT_URL", "SNOWFLAKE_PAT")
    print("credentials present:", have)
    if not all(have.values()):
        print("SKIPPED: nothing was sent anywhere.")
        return 2
    from pydantic import BaseModel

    from config import cfg
    from rag_core.claims import answer_schema, parse_answer
    from rag_core.config import RagConfig
    from rag_core.errors import ProviderError
    from rag_core.gateway import Delta, build_gateway

    rag = RagConfig.from_config(cfg)
    passage = "The authors train their model on a corpus of ten thousand public news articles."

    class Source:
        label, text = "S1", passage

    messages = [{"role": "system", "content": "Answer only from the source. Reply with claims, each with a word-for-word quote."},
                {"role": "user", "content": f'<source id="S1">{passage}</source>\nWhat data do they train on?'}]
    gateway = build_gateway(rag)
    provider = gateway.providers[0] if args.provider is None else build_gateway(replace(rag, providers=[args.provider])).providers[0]
    ok = True
    try:
        items = list(provider.stream(messages, timeout_s=90, max_output_tokens=rag.max_output_tokens, temperature=rag.temperature,
                                     response_schema=answer_schema(["S1"])))
    except ProviderError as exc:
        print(f"generator ({provider.name}): FAILED kind={exc.kind} status={exc.status} class={exc.error_class}: {exc}")
        ok = False
    else:
        deltas, final = [i for i in items if isinstance(i, Delta)], items[-1]
        parsed = parse_answer("".join(d.text for d in deltas), [Source()])
        print(f"generator ({provider.name}): model={provider.model} pieces={len(deltas)} valid_json={parsed.complete} status={parsed.status} "
              f"claims={len(parsed.claims)} quotes_verified={parsed.quotes} finish={final.finish_reason} prompt={final.prompt_tokens} "
              f"cached={final.cached_tokens} output={final.completion_tokens} reasoning={final.reasoning_tokens}")
        ok = parsed.complete
    if not args.no_judge:
        from eval.judge_core import JudgeError, JudgeRateLimited, JudgeSettings
        from eval.snowflake_judge import build_snowflake_raw

        class Verdict(BaseModel):
            supported: bool
            reason: str

        judge = rag.judge
        js = JudgeSettings(model=judge["model"], temperature=judge["temperature"], thinking_budget=judge["thinking_budget"],
                           max_output_tokens=judge["max_output_tokens"])
        try:
            reply = asyncio.run(build_snowflake_raw(js)(f"Source: {passage}\nClaim: They train on news articles.\nIs the claim supported?", Verdict))
            parsed_ok = Verdict.model_validate_json(reply.text).supported
            print(f"judge: model={js.model} valid_json=True supported={parsed_ok} prompt={reply.prompt_tokens} output={reply.output_tokens}")
        except (JudgeError, JudgeRateLimited, ValueError) as exc:
            print(f"judge: FAILED {type(exc).__name__}: {str(exc)[:300]}")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
