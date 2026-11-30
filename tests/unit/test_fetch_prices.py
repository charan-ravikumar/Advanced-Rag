"""scripts/fetch_prices.py on a small synthetic table (the real PDF is not part of the repository). No network."""

import pytest

from scripts import fetch_prices as fp

HEAD = "Table 6({}): Snowflake AI Features Table, "
TABLE = f"""Snowflake Service Consumption Table Effective: November 20, 2026
{HEAD.format('a')}Cortex AI Functions
AI_COMPLETE – claude-sonnet-5-55 1.20 6.00 0.060 AI_COMPLETE – gemini-4-argon5, 23 1.20 6.00 0.06
AI_COMPLETE – claude-sonnet-5-5-long-context5 9.00 9.00 9.00
{HEAD.format('b')}Cortex Inference with Prompt Caching Input Output Cache Write Cache Read
claude-haiku-5-55 0.05 0.25 0.063 0.005 claude-haiku-5-5-long-context5 0.25 1.25 0.313 0.025
claude-sonnet-5 1.00 5.00 1.25 0.10 claude-sonnet-5-55 1.00 5.00 1.25 0.05 deepseek-v4-flash5 0.22 0.66 - 0.007
{HEAD.format('d')}Cortex Agents Input Output Cache Write Cache Read
claude-sonnet-5-55 1.30 6.50 1.625 0.13
"""


def test_each_route_reads_its_own_table_and_converts_credits_to_usd():
    assert fp.build_prices(TABLE, ["claude-sonnet-5-5"], ["gemini-4-argon"], 2.0) == {
        "claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cached_input": 0.1, "cache_write": 2.5},
        "gemini-4-argon": {"input": 2.4, "output": 12.0, "cached_input": 0.12}}
    assert fp.build_prices(TABLE, [], ["claude-sonnet-5-5"], 2.2)["claude-sonnet-5-5"] == {"input": 2.64, "output": 13.2, "cached_input": 0.132}
    assert fp.rest_credits(TABLE, "claude-sonnet-5")["cached_input"] == 0.10  # not confused with claude-sonnet-5-5
    assert fp.rest_credits(TABLE, "deepseek-v4-flash")["cache_write"] is None
    assert fp.effective_date(TABLE) == "November 20, 2026"


@pytest.mark.parametrize("text,model", [(TABLE, "claude-opus-5-5"), (TABLE + f"{HEAD.format('b')}x claude-haiku-5-5 9.00 9.00 9.00 9.00", "claude-haiku-5-5")])
def test_a_missing_or_ambiguous_price_is_an_error_never_a_guess(text, model):
    with pytest.raises(fp.PriceError):
        fp.rest_credits(text, model)


def test_write_replaces_only_the_generation_prices_block_and_is_repeatable(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("other:\n  prices: 1\ngeneration:\n  a: 1\n  prices: {}\n  b: 2\n", encoding="utf-8")
    table = tmp_path / "t.txt"
    table.write_text(TABLE, encoding="utf-8")
    args = ["--text", str(table), "--config", str(config), "--write"]
    assert fp.main(args) == 0
    first = config.read_text(encoding="utf-8")
    import yaml

    data = yaml.safe_load(first)
    assert data["other"] == {"prices": 1} and data["generation"]["a"] == 1 and data["generation"]["b"] == 2
    assert data["generation"]["prices"]["claude-sonnet-5-5"]["output"] == 12.0  # the configured route is AI_COMPLETE (snowflake_sql)
    assert "November 20, 2026" in first and "of the extracted text" in first
    assert fp.main(args) == 0 and config.read_text(encoding="utf-8") == first


def test_nothing_is_written_when_a_price_is_missing(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("generation:\n  prices: {}\n", encoding="utf-8")
    table = tmp_path / "t.txt"
    table.write_text(TABLE, encoding="utf-8")
    assert fp.main(["--text", str(table), "--config", str(config), "--write", "--model", "no-such-model"]) == 1
    assert config.read_text(encoding="utf-8") == "generation:\n  prices: {}\n"
