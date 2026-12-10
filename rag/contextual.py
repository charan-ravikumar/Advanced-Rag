"""Optional contextual header: ``'<paper title> | <section title>\n<chunk text>'``.

The header is added only to the text that is EMBEDDED and to the text that feeds the BM25 sparse vector. The stored chunk (``Chunk.text``, the
payload, the offsets, what a reader or the generator sees) stays the raw chunk. ``HeaderText`` is the callable ``Chunk -> str`` that the store,
the lexical index and ingestion share, so the three can never disagree. ``describe`` goes into the ingest signature."""

from __future__ import annotations

from collections.abc import Mapping

SEPARATOR = " | "


def header_text(title: str, section: str, text: str, separator: str = SEPARATOR) -> str:
    return f"{title}{separator}{section}\n{text}"


class HeaderText:
    """``titles``: doc_id -> paper title (a label only; chunks are keyed by the Qasper paper id)."""

    def __init__(self, titles: Mapping[str, str], separator: str = SEPARATOR):
        self.titles, self.separator = dict(titles), separator

    def __call__(self, chunk) -> str:
        return header_text(self.titles.get(chunk.doc_id, ""), chunk.section, chunk.text, self.separator)

    def describe(self) -> list:
        return ["title-section-header", self.separator]


def titles_of(corpus: Mapping[str, dict]) -> dict[str, str]:
    return {doc_id: str(paper.get("title") or "") for doc_id, paper in corpus.items()}
