import logging
import warnings
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from app.core.interfaces import Ingestor
from app.core.types import NormalizedPayload
from app.utils.chunking import split_by_headings, split_text


logging.getLogger("pypdf").setLevel(logging.ERROR)
logging.getLogger("pypdf._text_extraction").setLevel(logging.ERROR)
logging.getLogger("pypdf._text_extraction._layout_mode").setLevel(logging.ERROR)


class PdfIngestor(Ingestor):
    """PDF ingestion extracts page-aware, heading-enriched text for precise retrieval."""

    def ingest(self, *, file_path: str, source_id: str, metadata: dict | None = None, **kwargs) -> NormalizedPayload:
        reader = PdfReader(file_path)
        chunks: list[str] = []
        chunk_metadata: list[dict] = []
        page_count = len(reader.pages)

        for index, page in enumerate(reader.pages, start=1):
            # layout mode preserves heading-like line structure in most PDFs
            text = self._extract_page_text(page)

            if not text.strip():
                continue

            for heading, body in split_by_headings(text):
                if not body.strip():
                    continue
                # Prepend the heading so the embedding captures section context
                enriched = f"[{heading}]\n{body}" if heading else body
                chunks.append(enriched)
                chunk_metadata.append({
                    "page": index,
                    "page_count": page_count,
                    "heading": heading,
                })

        # Index the PDF outline/bookmarks as a standalone searchable chunk
        outline_items = self._flatten_outline(reader)
        if outline_items:
            outline_text = "Table of Contents:\n" + "\n".join(outline_items)
            for chunk in split_text(outline_text, chunk_size=700, overlap=80):
                chunks.append(chunk)
                chunk_metadata.append({"page": 1, "page_count": page_count, "section": "outline"})

        return NormalizedPayload(
            source_type="pdf",
            source_id=source_id,
            chunks=chunks,
            metadata={"file_name": Path(file_path).name, **(metadata or {})},
            chunk_metadata=chunk_metadata,
        )

    def _extract_page_text(self, page: Any) -> str:
        # pypdf emits repeated rotated-text warnings for some layouts;
        # suppress that known message to keep indexing output clean.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Rotated text discovered\. Output will be incomplete\.",
            )
            try:
                return page.extract_text(extraction_mode="layout") or ""
            except TypeError:
                return page.extract_text() or ""

    def _flatten_outline(self, reader: PdfReader) -> list[str]:
        try:
            outline_root = getattr(reader, "outline", None)
            if not outline_root:
                return []
            items: list[str] = []
            self._walk_outline_nodes(reader, outline_root, items)
            return items
        except Exception:
            return []

    def _walk_outline_nodes(self, reader: PdfReader, nodes: Any, out: list[str]) -> None:
        if isinstance(nodes, list):
            for node in nodes:
                self._walk_outline_nodes(reader, node, out)
            return

        title = getattr(nodes, "title", None)
        if title:
            page_num = self._safe_outline_page(reader, nodes)
            page_hint = f" (page {page_num})" if page_num else ""
            out.append(f"- {title}{page_hint}")

        children = getattr(nodes, "children", None)
        if children:
            self._walk_outline_nodes(reader, list(children), out)

    def _safe_outline_page(self, reader: PdfReader, node: Any) -> int | None:
        try:
            return int(reader.get_destination_page_number(node)) + 1
        except Exception:
            return None
