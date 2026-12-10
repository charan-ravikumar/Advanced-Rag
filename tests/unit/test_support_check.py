"""rag_core.support: the optional per-claim support check. Fake providers only: no network, no key."""

import json

from rag_core import prompts
from rag_core.gateway import Final
from rag_core.schemas import Claim, SpanCitation
from rag_core.support import (
    NOT_SUPPORTED,
    PARTIAL,
    SUPPORTS,
    SupportChecker,
    combine,
    parse_verdict,
)
from tests.unit.rag_core_fakes import (
    ScriptedProvider,
    answer_json,
    ok,
)
from tests.unit.test_rag_core_service import Q, done_of, events, make


class VerdictProvider:
    """Answers each support question with the verdict chosen by a function of (claim, passage)."""

    def __init__(self, decide, finish="stop"):
        self.decide, self.finish, self.calls = decide, finish, []

    def stream(self, messages, *, timeout_s, max_output_tokens, temperature, response_schema=None):
        self.calls.append({"messages": messages, "temperature": temperature, "schema": response_schema})
        user = messages[1]["content"]
        claim, passage = user.split("<claim>\n")[1].split("\n</claim>")[0], user.split("<passage>\n")[1].split("\n</passage>")[0]
        verdict = self.decide(claim, passage)
        yield json.dumps({"verdict": verdict}) if isinstance(verdict, str) else verdict
        yield Final(self.finish, 30, 5)


def adapt(provider):
    from rag_core.gateway import Delta

    class Wrapper:
        calls = provider.calls

        def stream(self, *a, **k):
            for item in provider.stream(*a, **k):
                yield Delta(item) if isinstance(item, str) else item

    return Wrapper()


def claim(text, *quotes, verified=True):
    return Claim(text=text, citations=[SpanCitation(source=f"S{i + 1}", quote=q, verified=verified) for i, q in enumerate(quotes)])


def test_the_verdict_schema_prompt_and_temperature_are_strict_and_versioned():
    assert prompts.SUPPORT_SCHEMA["required"] == ["verdict"] and prompts.SUPPORT_SCHEMA["properties"]["verdict"]["enum"] == ["SUPPORTS", "PARTIAL", "NOT_SUPPORTED"]
    provider = VerdictProvider(lambda c, p: "SUPPORTS")
    SupportChecker(adapt(provider)).check_claims([claim("A <b> claim.", "the passage & more")])
    call = provider.calls[0]
    assert call["temperature"] == 0.0 and call["schema"] == prompts.SUPPORT_SCHEMA
    assert "&lt;b&gt;" in call["messages"][1]["content"] and "the passage &amp; more" in call["messages"][1]["content"]  # untrusted text is escaped
    assert prompts.SUPPORT_PROMPT_VERSION and SupportChecker(adapt(provider)).identity.endswith(prompts.SUPPORT_PROMPT_VERSION)


def test_a_claims_verdict_combines_its_quotes():
    assert combine([]) == (NOT_SUPPORTED, "no_verified_quote")
    assert combine([NOT_SUPPORTED, SUPPORTS])[0] == SUPPORTS and combine([NOT_SUPPORTED, PARTIAL])[0] == PARTIAL
    assert combine([NOT_SUPPORTED, NOT_SUPPORTED])[0] == NOT_SUPPORTED
    assert combine([NOT_SUPPORTED, None]) == (None, "unknown") and combine([None, SUPPORTS])[0] == SUPPORTS


def test_only_verified_quotes_are_asked_about_and_a_claim_without_one_is_not_supported():
    provider = VerdictProvider(lambda c, p: "SUPPORTS" if "good" in p else "NOT_SUPPORTED")
    checker = SupportChecker(adapt(provider))
    claims = [claim("One.", "good passage"), claim("Two.", "made up quote", verified=False), claim("Three.", "bad passage")]
    out = checker.mark(claims)
    assert [c.support for c in claims] == [SUPPORTS, NOT_SUPPORTED, NOT_SUPPORTED]
    assert out[1].reason == "no_verified_quote" and len(provider.calls) == 2  # the unverified quote never reaches the model


def test_a_reply_that_is_not_the_schema_or_a_failed_call_gives_unknown_not_a_guess():
    for reply in ("SUPPORTS", '{"verdict": "MAYBE"}', '{"verdict": "SUPPORTS", "why": "x"}', ""):
        assert parse_verdict(reply) is None
    bad = SupportChecker(adapt(VerdictProvider(lambda c, p: "this is not json")))
    assert bad.mark([claim("X.", "p")])[0].verdict is None and bad.stats["failed"] == 1
    cut = SupportChecker(adapt(VerdictProvider(lambda c, p: "SUPPORTS", finish="length")))
    assert cut.mark([claim("X.", "p")])[0].verdict is None  # a reply cut at the output limit is not trusted
    boom = ScriptedProvider("p", "m", [[RuntimeError("down")]])
    down = SupportChecker(boom)
    assert down.mark([claim("X.", "p")])[0].verdict is None and down.stats["failed"] == 1 and len(boom.calls) == 2  # one retry


def test_verdicts_are_cached_by_claim_quote_model_and_prompt_version(tmp_path):
    provider = VerdictProvider(lambda c, p: "PARTIAL")
    path = tmp_path / "sv.sqlite"
    first = SupportChecker(adapt(provider), cache_path=path)
    first.mark([claim("Same.", "same passage")])
    again = SupportChecker(adapt(provider), cache_path=path)
    c = claim("Same.", "same passage")
    again.mark([c])
    assert c.support == PARTIAL and len(provider.calls) == 1 and again.stats["cached"] == 1
    again.mark([claim("Different.", "same passage")])
    assert len(provider.calls) == 2


def test_the_service_marks_claims_only_when_given_a_checker_and_keys_the_cache_by_it():
    reply = answer_json(("Attention weighs the tokens.", ["S1"]), ("It scales.", ["S2"]))
    plain, *_ = make([ok(reply)])
    assert [c.support for c in done_of(events(plain)).claims] == [None, None]
    provider = VerdictProvider(lambda c, p: NOT_SUPPORTED if "scales" in c else SUPPORTS)
    marked, *_ = make([ok(reply)])
    marked.support_checker = SupportChecker(adapt(provider))
    result = done_of(events(marked))
    assert [c.support for c in result.claims] == [SUPPORTS, NOT_SUPPORTED] and "support" in result.model_dump()["claims"][0]
    resolved = marked._resolve_prompt("long")
    assert marked._cache_key(Q, None, False, "long", resolved) != plain._cache_key(Q, None, False, "long", plain._resolve_prompt("long"))
    assert len(provider.calls) == 2
    done_of(events(marked))  # the marked answer is served from the cache: no second round of calls
    assert len(provider.calls) == 2


def test_a_broken_checker_never_breaks_the_answer():
    class Boom:
        identity = "support:boom:1"

        def mark(self, claims):
            raise RuntimeError("down")

    svc, *_ = make([ok(answer_json(("Attention weighs the tokens.", ["S1"])))])
    svc.support_checker = Boom()
    result = done_of(events(svc))
    assert result.claims[0].support is None and not result.degraded and result.answer.startswith("Attention weighs")



def test_the_pilot_is_a_fixed_even_spread_over_the_sorted_answers():
    from scripts.run_support import long_rows, pilot_rows

    rows = [{"baseline": b, "question_id": f"q{i:02}", "mode": "long", "claims": [{"text": "c"}], "abstained": False} for b in ("B5", "B1") for i in range(10)]
    rows += [{"baseline": "B0", "question_id": "z", "mode": "long", "claims": [{"text": "c"}]}, {"baseline": "B1", "question_id": "a", "mode": "short", "claims": [{"text": "c"}]},
             {"baseline": "B1", "question_id": "b", "mode": "long", "claims": [], "abstained": True}]
    answers = long_rows(rows)
    assert len(answers) == 20 and answers[0]["baseline"] == "B1" and answers[-1]["baseline"] == "B5"
    pilot = pilot_rows(answers, 4)
    assert [r["baseline"] for r in pilot] == ["B1", "B1", "B5", "B5"] and pilot == pilot_rows(answers, 4) and len(pilot_rows(answers, 99)) == 20


def test_support_eval_scores_the_checker_against_the_human_labels_and_corrects_the_arm_rate():
    from eval.support_eval import analyse

    def row(i, supported):
        return {"baseline": "B1", "mode": "long", "question_id": f"q{i}", "claims": [{"text": f"claim {i}"}],
                "judge": {"claims": [{"claim": 1, "supported": supported}]}}

    rows = [row(i, i % 5 != 0) for i in range(100)]  # the gemini judge calls every fifth claim unsupported
    truth_unsupported = {i for i in range(100) if i % 10 == 0}  # the human says only every tenth is unsupported
    verdicts = {("B1", f"q{i}", f"claim {i}"): ("NOT_SUPPORTED" if i in truth_unsupported else "SUPPORTS") for i in range(100)}  # a perfect checker
    key, sheet = {}, {}
    for n, i in enumerate([0, 5, 10, 15, 1, 2, 3, 4, 6, 7, 20, 25, 30, 40, 50, 11, 12, 13, 14, 16]):
        key[str(n)] = {"kind": "support", "arm": "B1", "question_id": f"q{i}", "judge_label": "yes" if i % 5 else "no"}
        sheet[str(n)] = {"answer_or_claim": f"claim {i}", "human_label": "no" if i in truth_unsupported else "yes"}
    res = analyse(rows, verdicts, key, sheet, arms=("B1",))
    assert res["agreement_strict"]["precision"] == 1.0 and res["agreement_strict"]["recall"] == 1.0 and res["agreement_strict"]["quotable"]
    arm = res["arms"]["B1"]["strict"]
    assert abs(arm["estimate"] - 0.10) < 1e-9 and arm["ci_low"] <= 0.10 <= arm["ci_high"]  # perfect checker: the rate is the truth, 10%
    assert res["arms"]["B1"]["claims"] == 100 and res["arms"]["B1"]["gemini_unsupported_share"] == 0.2
