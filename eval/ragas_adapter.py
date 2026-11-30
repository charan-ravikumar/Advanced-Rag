"""RAGAS 0.4.4 wired to this project's cached judge (EVALUATION venv only: ragas is imported inside the functions).

* ``make_ragas_llm``: a RAGAS LLM that delegates to ``eval/judge_core.py::CachingJudge`` (cache, retries); the network call is whatever raw
  judge it wraps, in production ``eval/snowflake_judge.py`` (batched AI_COMPLETE).
* ``make_minilm_embedding``: the local pinned MiniLM as a ``BaseRagasEmbedding`` (used by answer relevancy; nothing is sent anywhere).
* ``RagasScorer``: the four metrics, run concurrently over many items on one event loop."""

from __future__ import annotations

import asyncio
import math
import os

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # before anything can import ragas

from collections.abc import Callable, Sequence  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

from eval.judge_core import CachingJudge, JudgeError, JudgeSettings, JudgeStats  # noqa: E402

ANSWER_METRICS = ("Faithfulness", "AnswerRelevancy")
CONTEXT_METRICS = ("ContextPrecision", "ContextRecall")


def package_version(name: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def make_ragas_llm(judge: CachingJudge):
    """A RAGAS-compatible LLM (the collections metrics require an ``InstructorBaseRagasLLM``) that delegates to the cached judge."""
    from ragas.llms.base import InstructorBaseRagasLLM

    class CachedJudgeLLM(InstructorBaseRagasLLM):
        def __init__(self, inner: CachingJudge):
            self.judge = inner

        def generate(self, prompt, response_model):
            return self.judge.generate(prompt, response_model)

        async def agenerate(self, prompt, response_model):
            return await self.judge.agenerate(prompt, response_model)

    return CachedJudgeLLM(judge)


def make_minilm_embedding(embedder):
    """The local sentence embedder as a ``BaseRagasEmbedding`` (``embed_text`` / ``aembed_text``; the batch methods are derived by RAGAS)."""
    from ragas.embeddings.base import BaseRagasEmbedding

    class MiniLMEmbedding(BaseRagasEmbedding):
        def __init__(self, inner):
            super().__init__(cache=None)
            self.inner = inner

        def embed_text(self, text: str, **kwargs):
            return [float(x) for x in self.inner.encode_query(text)]

        async def aembed_text(self, text: str, **kwargs):
            return await asyncio.to_thread(self.embed_text, text)

    return MiniLMEmbedding(embedder)


class RagasScorer:
    """``score_all(items)``: each item is ``{"metrics": [names], "question", "answer", "contexts", "reference"}``; returns one dict per item,
    ``{name: score or None}``, and the errors. A metric that fails stays None; a quota stop is raised."""

    def __init__(self, raw, cache, settings: JudgeSettings, stats: JudgeStats, embeddings, *, version: str, sleep=None, strictness: int = 1,
                 concurrency: int = 96):
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecisionWithReference,
            ContextRecall,
            Faithfulness,
        )

        def llm(metric: str):
            return make_ragas_llm(CachingJudge(raw, cache, settings, metric, version, stats, **({"sleep": sleep} if sleep else {})))

        self.metrics = {"Faithfulness": Faithfulness(llm=llm("faithfulness")),
                        "AnswerRelevancy": AnswerRelevancy(llm=llm("answer_relevancy"), embeddings=embeddings, strictness=strictness),
                        "ContextPrecision": ContextPrecisionWithReference(llm=llm("context_precision")),
                        "ContextRecall": ContextRecall(llm=llm("context_recall"))}
        self.concurrency = concurrency

    async def _one(self, name: str, item: dict) -> float | None:
        metric = self.metrics[name]
        if name == "Faithfulness":
            result = await metric.ascore(user_input=item["question"], response=item["answer"], retrieved_contexts=item["contexts"])
        elif name == "AnswerRelevancy":
            result = await metric.ascore(user_input=item["question"], response=item["answer"])
        else:
            result = await metric.ascore(user_input=item["question"], retrieved_contexts=item["contexts"], reference=item["reference"])
        value = float(result.value)
        return None if math.isnan(value) else value

    def score_all(self, items: Sequence[dict], *, log: Callable[[str], None] = lambda m: None) -> tuple[list[dict], list[dict]]:
        errors: list[dict] = []
        results: list[dict] = [{name: None for name in item["metrics"]} for item in items]

        async def run() -> None:
            loop = asyncio.get_running_loop()
            loop.set_default_executor(ThreadPoolExecutor(max_workers=self.concurrency))  # the judge calls block a thread each while they wait for a batch
            gate = asyncio.Semaphore(self.concurrency)
            done = 0
            jobs = [(i, name) for i, item in enumerate(items) for name in item["metrics"]]

            async def job(i: int, name: str) -> None:
                nonlocal done
                async with gate:
                    try:
                        results[i][name] = await self._one(name, items[i])
                    except JudgeError as exc:
                        errors.append({"item": i, "metric": name, "error": str(exc)[:200]})
                done += 1
                if done % 100 == 0 or done == len(jobs):
                    log(f"  ragas: {done}/{len(jobs)} scores")

            await asyncio.gather(*(job(i, name) for i, name in jobs))

        asyncio.run(run())
        return results, errors
