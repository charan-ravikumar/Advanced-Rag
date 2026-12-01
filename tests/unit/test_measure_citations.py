"""scripts/measure_citations.py on made-up rows."""

from __future__ import annotations

from scripts.measure_citations import checks, measure


def test_the_three_quote_checks():
    source = "alpha  beta\ngamma <delta> epsilon"
    assert checks("gamma <delta> epsilon", source) == {"exact": True, "unescaped": True, "verified": True}
    assert checks("gamma &lt;delta&gt; epsilon", source) == {"exact": False, "unescaped": True, "verified": True}
    assert checks("alpha beta gamma", source) == {"exact": False, "unescaped": False, "verified": True}
    assert checks("gamma", source) == {"exact": True, "unescaped": True, "verified": False}
    assert checks("", source) == {"exact": False, "unescaped": False, "verified": False}


def test_measure_counts_invalid_replies_and_mismatches():
    cite = {"source": "S1", "quote": "one two three", "verified": True}
    base = {"mode": "long", "paper_id": "p", "abstained": False, "used_sources": [{"label": "S1", "text": "one two three"}]}
    rows = [base | {"errors": [], "claims": [{"text": "A claim.", "citations": [cite, cite | {"quote": "four five six", "verified": False}]}]},
            base | {"errors": ["invalid_output"], "claims": []}]
    got = measure(rows)
    assert got["invalid_replies"] == 1 and got["invalid_reply_rate"]["value"] == 0.5
    assert got["citations"] == 2 and got["quote_mismatch"]["verified"]["count"] == 1 and got["verified_differs_from_saved_flag"] == 0
