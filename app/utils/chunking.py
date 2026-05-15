import re
from typing import List

# ---------------------------------------------------------------------------
# Heading detection — matches common PDF/document heading patterns while
# preserving the original newline-bearing text (before whitespace collapse).
# ---------------------------------------------------------------------------
_HEADING_RES: list[re.Pattern] = [
    re.compile(
        r"^((?:Chapter|CHAPTER|Section|SECTION|Part|PART|Appendix|APPENDIX)"
        r"\s+[\dIVXivx]+[\.\:\-]?\s*.{0,120})$",
        re.MULTILINE,
    ),
    re.compile(r"^((?:\d+\.){1,3}\d*\s+\S.{0,120})$", re.MULTILINE),  # 1. / 1.1 / 1.1.1
    re.compile(r"^([A-Z][A-Z &\-]{5,70})$", re.MULTILINE),            # ALL-CAPS titles
    re.compile(r"^(#{1,6} .{1,120})$", re.MULTILINE),                  # Markdown headings
]


def _detect_sections(text: str) -> list[tuple[int, str]]:
    """Return sorted (offset, heading_text) list for all detected headings."""
    found: dict[int, str] = {}
    for pattern in _HEADING_RES:
        for m in pattern.finditer(text):
            h = m.group(1).strip()
            if len(h) >= 4 and m.start() not in found:
                found[m.start()] = h
    return sorted(found.items())


def split_by_headings(
    text: str, max_size: int = 750, overlap: int = 100
) -> list[tuple[str, str]]:
    """
    Split *structured* text (newlines preserved) into (heading, body) pairs.

    - Each section from one heading to the next becomes one or more chunks.
    - The section heading is returned alongside each chunk so callers can
      prepend it for embedding enrichment.
    - Falls back to plain character splitting when no headings are found.
    """
    if not text or not text.strip():
        return []

    section_starts = _detect_sections(text)
    if not section_starts:
        return [("", chunk) for chunk in _char_split(text, max_size, overlap)]

    result: list[tuple[str, str]] = []

    # Text before the first heading
    pre = text[: section_starts[0][0]].strip()
    if pre:
        for chunk in _char_split(pre, max_size, overlap):
            result.append(("", chunk))

    for idx, (h_pos, heading) in enumerate(section_starts):
        # Body starts after the heading line
        newline_pos = text.find("\n", h_pos)
        body_start = (newline_pos + 1) if newline_pos != -1 else (h_pos + len(heading))
        body_end = section_starts[idx + 1][0] if idx + 1 < len(section_starts) else len(text)
        body = text[body_start:body_end].strip()

        if not body:
            # Heading only — still index it so heading-only queries work
            result.append((heading, heading))
        else:
            for chunk in _char_split(body, max_size, overlap):
                result.append((heading, chunk))

    return result


def _char_split(text: str, max_size: int, overlap: int) -> list[str]:
    """
    Sentence-boundary-respecting character splitter.
    Works on raw text (handles both newline-rich and collapsed input).
    """
    if max_size <= 0:
        raise ValueError("max_size must be > 0")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    # Ensure overlap cannot stall the cursor when max_size is small.
    # Cap overlap to avoid chunk explosion on small max_size values.
    effective_overlap = max(0, min(overlap, max_size // 3, max_size - 1))

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_size)
        if end < len(cleaned):
            window = cleaned[start:end]
            best = max(
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
                window.rfind("; "),
                window.rfind(", "),
            )
            if best > int(max_size * 0.45):
                end = start + best + 2
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        next_start = max(0, end - effective_overlap)
        # Guard against non-advancing cursor due to tiny chunk sizes.
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


def _looks_like_json(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith("{") and stripped.endswith("}"):
        return True
    if stripped.startswith("[") and stripped.endswith("]"):
        return True
    return False


def _split_by_lines(text: str, max_size: int) -> list[str]:
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current and (current_len + line_len > max_size):
            chunks.append("\n".join(current))
            current = [line]
            current_len = line_len
        else:
            current.append(line)
            current_len += line_len

    if current:
        chunks.append("\n".join(current))
    return chunks


def _is_table_like(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 6:
        return False
    delimiter_hits = 0
    for line in lines[:24]:
        if (
            line.count("|") >= 2
            or line.count(",") >= 2
            or line.count("\t") >= 2
            or re.search(r"\s{2,}\S+\s{2,}", line) is not None
        ):
            delimiter_hits += 1
    return delimiter_hits >= max(4, len(lines[:24]) // 3)


# ---------------------------------------------------------------------------
# Backward-compatible entry point for non-PDF ingestors
# ---------------------------------------------------------------------------
def split_text(text: str, chunk_size: int = 750, overlap: int = 100) -> List[str]:
    """General-purpose chunking for mixed data sources (docs, JSON, tables, prose)."""
    if not text or not text.strip():
        return []

    if _looks_like_json(text):
        # JSON-like payloads are better chunked along line boundaries than collapsed prose.
        return _split_by_lines(text, max_size=chunk_size)

    if _is_table_like(text):
        # Preserve row-like structure for DB/API outputs and OCR tables.
        return _split_by_lines(text, max_size=chunk_size)

    # For structured text, keep heading context in each chunk.
    heading_pairs = split_by_headings(text, max_size=chunk_size, overlap=overlap)
    if heading_pairs:
        chunks = [f"[{heading}]\n{body}" if heading else body for heading, body in heading_pairs if body.strip()]
        if chunks:
            return chunks

    return _char_split(text, chunk_size, overlap)
