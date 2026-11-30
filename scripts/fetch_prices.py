"""Write ``generation.prices`` in config.yaml from Snowflake's Service Consumption Table (a public PDF).

    python scripts/fetch_prices.py                      # download, parse, PRINT the block (changes nothing)
    python scripts/fetch_prices.py --write              # and replace generation.prices in config.yaml
    python scripts/fetch_prices.py --text table.txt     # parse text already extracted from the PDF (no download, no PDF library); add
                                                        # --pdf table.pdf so that the recorded sha256 is the PDF's

Which rows are read, because the same model has a different rate in every table:
* models called through the Cortex REST API (``generation.snowflake_model`` when the primary provider is ``snowflake``, and ``--model``): Table 6(b), "Cortex Inference
  with Prompt Caching", columns input, output, cache write, cache read;
* models called through the SQL function AI_COMPLETE (``generation.snowflake_model`` when the primary provider is ``snowflake_sql``, the judge
  when ``generation.judge.provider`` is ``snowflake``, and ``--function-model``): Table 6(a), the ``AI_COMPLETE - <model>`` rows, columns input, output, cached input.

The table lists AI CREDITS per million tokens. USD = credits x the price of one AI credit, which depends on routing: 2.00 USD with global
routing, 2.20 USD with regional routing (docs.snowflake.com/en/user-guide/snowflake-cortex/pricing, read 2026-11-30; your contract may
differ: pass ``--credit-price``). Only prompts of the standard tier are read, never a ``-long-context`` row. Warehouse compute is not included.

Nothing is guessed: a model that is not found, or found with two different rates, is an error and nothing is written. Extracting the PDF needs
``pypdf`` (not a project dependency) or the ``pdftotext`` program; without either, use ``--text``. The only network request is the download of
the public PDF; no project data is sent."""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE_URL = "https://www.snowflake.com/legal-files/CreditConsumptionTable.pdf"
CREDIT_PRICE_USD = {"global": 2.00, "regional": 2.20}
_NUMBER = r"(\d+(?:\.\d+)?|-)"
_FOOTNOTE = r"(?:\d{1,2}(?:\s*,\s*\d{1,2})*)?"  # footnote marks are glued to the model name by text extraction: "claude-sonnet-5-55"


class PriceError(Exception):
    """The table could not be read, or a requested model has no unambiguous price. Nothing is written."""


def download(url: str = SOURCE_URL) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "price-fetcher/1.0"})
    with urllib.request.urlopen(request, timeout=60) as reply:  # noqa: S310: a fixed https URL
        return reply.read()


def extract_text(pdf: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        pass
    else:
        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(pdf)).pages)
    tool = shutil.which("pdftotext")
    if tool:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "table.pdf"
            source.write_bytes(pdf)
            return subprocess.run([tool, "-raw", str(source), "-"], check=True, capture_output=True, text=True).stdout
    raise PriceError("no PDF text extractor: install pypdf (needs the owner's approval for the lock file) or pdftotext, or pass --text")


def effective_date(text: str) -> str:
    found = re.search(r"Service Consumption Table\s+Effective:?\s*([A-Z][a-z]+ \d{1,2}, \d{4})", " ".join(text.split()))
    if not found:
        raise PriceError("this does not look like the Service Consumption Table (no 'Effective:' date)")
    return found.group(1)


def _table_segments(flat: str, letter: str) -> list[str]:
    """The text of every page part of Table 6(<letter>): from its header to the next header of any Table 6."""
    headers = list(re.finditer(r"Table 6\(([a-z])\): Snowflake AI Features Table", flat))
    return [flat[h.start():(headers[i + 1].start() if i + 1 < len(headers) else len(flat))] for i, h in enumerate(headers) if h.group(1) == letter]


def _rate(value: str) -> float | None:
    return None if value == "-" else float(value)


def _unique(model: str, table: str, rows: set[tuple]) -> tuple:
    if not rows:
        raise PriceError(f"{model}: no row in Table {table}")
    if len(rows) > 1:
        raise PriceError(f"{model}: {len(rows)} different rows in Table {table}: {sorted(rows, key=str)}")
    return rows.pop()


def rest_credits(text: str, model: str) -> dict:
    """AI credits per million tokens of ``model`` in Table 6(b) (Cortex REST API)."""
    flat = " ".join(text.split())
    pattern = re.compile(rf"(?<![\w.\-]){re.escape(model)}{_FOOTNOTE}\s+{_NUMBER}\s+{_NUMBER}\s+{_NUMBER}\s+{_NUMBER}(?![\w.])")
    rows = {m.groups() for segment in _table_segments(flat, "b") for m in pattern.finditer(segment)}
    inp, out, write, read = _unique(model, "6(b)", rows)
    return {"input": _rate(inp), "output": _rate(out), "cached_input": _rate(read), "cache_write": _rate(write)}


def function_credits(text: str, model: str) -> dict:
    """AI credits per million tokens of ``AI_COMPLETE - model`` in Table 6(a)."""
    flat = " ".join(text.split())
    pattern = re.compile(rf"AI_COMPLETE\s*[–\-]\s*{re.escape(model)}{_FOOTNOTE}\s+{_NUMBER}\s+{_NUMBER}(?:\s+{_NUMBER})?(?![\w.])")
    rows = {m.groups() for segment in _table_segments(flat, "a") for m in pattern.finditer(segment)}
    inp, out, cached = _unique(model, "6(a)", rows)
    return {"input": _rate(inp), "output": _rate(out), "cached_input": None if cached is None else _rate(cached), "cache_write": None}


def to_usd(credits: dict, credit_price: float) -> dict:
    if credits["input"] is None or credits["output"] is None:
        raise PriceError("the table has no input or output rate for this model")
    return {k: round(v * credit_price, 6) for k, v in credits.items() if v is not None}


def build_prices(text: str, rest_models: list[str], function_models: list[str], credit_price: float) -> dict:
    both = sorted(set(rest_models) & set(function_models))
    if both:
        raise PriceError(f"{both}: priced once per model id, so a model cannot be both a REST and an AI_COMPLETE model here")
    prices = {m: to_usd(rest_credits(text, m), credit_price) for m in rest_models}
    prices.update({m: to_usd(function_credits(text, m), credit_price) for m in function_models})
    return prices


def render_block(prices: dict, *, effective: str, retrieved: str, sha256: str, routing: str, credit_price: float, function_models: list[str]) -> str:
    lines = ["  prices:                         # USD per MILLION tokens, written by scripts/fetch_prices.py: do not edit by hand",
             f"    # source: {SOURCE_URL}",
             f"    # table effective {effective}; retrieved {retrieved}; sha256 {sha256}",
             f"    # {credit_price:.2f} USD per AI credit ({routing} routing); warehouse compute not included"]
    for model in sorted(prices):
        table = "6(a) AI_COMPLETE" if model in function_models else "6(b) Cortex REST"
        body = ", ".join(f"{k}: {v}" for k, v in prices[model].items())
        lines.append(f'    "{model}": {{{body}}}   # Table {table}')
    return "\n".join(lines) + "\n"


def replace_prices(config_text: str, block: str) -> str:
    """``config_text`` with the ``prices`` key of the ``generation`` section (and its indented lines) replaced by ``block``."""
    lines = config_text.splitlines(keepends=True)
    section, start = None, None
    for i, line in enumerate(lines):
        if line[:1].isalpha():
            section = line.split(":", 1)[0]
        if section == "generation" and re.match(r"^  prices\s*:", line):
            start = i
            break
    if start is None:
        raise PriceError("config.yaml has no generation.prices key")
    end = start + 1
    while end < len(lines) and lines[end].startswith("    "):
        end += 1
    return "".join(lines[:start]) + block + "".join(lines[end:])


def configured_models() -> tuple[list[str], list[str]]:
    from config import cfg
    from rag_core.config import RagConfig

    rag = RagConfig.from_config(cfg)
    judge = [rag.judge["model"]] if rag.judge.get("provider") == "snowflake" else []
    if rag.providers[:1] == ["snowflake_sql"]:  # the answers go through AI_COMPLETE too: Table 6(a), not the REST table
        return [], list(dict.fromkeys([rag.snowflake_model] + judge))
    return [rag.snowflake_model], judge


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="replace generation.prices in the config file")
    parser.add_argument("--text", help="text already extracted from the PDF")
    parser.add_argument("--pdf", help="a local copy of the PDF (default: download it)")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--routing", choices=sorted(CREDIT_PRICE_USD), default="global")
    parser.add_argument("--credit-price", type=float, help="USD per AI credit (overrides --routing)")
    parser.add_argument("--model", action="append", default=[], help="another Cortex REST model to price (repeatable)")
    parser.add_argument("--function-model", action="append", default=[], help="another AI_COMPLETE model to price (repeatable)")
    args = parser.parse_args(argv)
    try:
        if args.text:
            raw = Path(args.pdf or args.text).read_bytes()  # the hash is of the PDF when it is given too
            text = Path(args.text).read_text(encoding="utf-8")
        else:
            raw = Path(args.pdf).read_bytes() if args.pdf else download()
            text = extract_text(raw)
        rest, functions = configured_models()
        rest = list(dict.fromkeys(rest + args.model))
        functions = list(dict.fromkeys(functions + args.function_model))
        credit_price = args.credit_price if args.credit_price is not None else CREDIT_PRICE_USD[args.routing]
        prices = build_prices(text, rest, functions, credit_price)
        block = render_block(prices, effective=effective_date(text), retrieved=datetime.now(timezone.utc).date().isoformat(),
                             sha256=hashlib.sha256(raw).hexdigest() + ("" if raw[:4] == b"%PDF" else " (of the extracted text)"), routing="custom" if args.credit_price is not None else args.routing,
                             credit_price=credit_price, function_models=functions)
        print(block, end="")
        if args.write:
            path = Path(args.config)
            path.write_bytes(replace_prices(path.read_text(encoding="utf-8"), block).encode("utf-8"))
            print(f"written to {path.name}")
    except (PriceError, OSError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
