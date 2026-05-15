import json
import re
from typing import List

from openai import OpenAI

from app.config import settings
from app.core.interfaces import Reasoner
from app.core.types import ReasoningResult
from app.models.schemas import RetrievalChunk


class OpenAIReasoner(Reasoner):
    """Reasoner isolates prompting/model policy from ingestion and retrieval concerns."""

    def __init__(self) -> None:
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url or None)

    _STRICT_THRESHOLD = 0.56
    _GUIDED_THRESHOLD = 0.50
    _VALID_MODES = {"auto", "strict", "guided"}
    _STRUCTURAL_KEYWORDS = {"table of contents", "toc", "chapters", "sections", "headings", "outline", "index"}
    _SOLVE_KEYWORDS = {
        "solve",
        "find",
        "determine",
        "calculate",
        "derive",
        "evaluate",
        "numerical",
        "example",
        "similar question",
        "given",
    }
    _FACTOID_PREFIXES = (
        "where",
        "who",
        "when",
        "which",
        "what",
    )
    _DEFINITION_PREFIXES = (
        "what is",
        "what are",
        "define",
        "definition of",
        "explain",
    )
    _TABLE_LOOKUP_TERMS = {"symbol", "dimension", "dimensions", "unit", "remarks", "physical quantity", "si unit"}
    _MCQ_HINTS = {
        "correct option",
        "correct answer",
        "right option",
        "right answer",
        "which option",
        "choose",
    }
    _TEMPORAL_ACTION_TERMS = {
        "return",
        "returned",
        "retire",
        "retired",
        "begin",
        "began",
        "start",
        "started",
        "move",
        "moved",
        "join",
        "joined",
        "discover",
        "discovered",
        "publish",
        "published",
        "born",
        "died",
    }
    _STOPWORDS = {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "and",
        "or",
        "with",
        "from",
        "by",
        "did",
        "does",
        "do",
        "where",
        "who",
        "when",
        "which",
        "what",
        "how",
        "why",
        "symbol",
        "dimensions",
        "dimension",
        "unit",
        "remarks",
        "physical",
        "quantity",
        "tell",
        "me",
        "correct",
        "answer",
        "option",
        "options",
        "true",
    }

    def answer(self, query: str, context_chunks: List[RetrievalChunk], request_metadata: dict | None = None) -> ReasoningResult:
        citations = [
            {
                "chunk_id": c.id,
                "score": c.score,
                "source_id": c.metadata.get("source_id"),
                "source_name": self._source_label(c.metadata),
                "source_type": c.metadata.get("source_type"),
                "page": c.metadata.get("page"),
                "page_count": c.metadata.get("page_count"),
            }
            for c in context_chunks
        ]

        query_profile = str((request_metadata or {}).get("query_profile") or self._infer_query_profile(query)).lower()
        mode = self._resolve_reasoning_mode(query=query, request_metadata=request_metadata or {})
        threshold = self._GUIDED_THRESHOLD if mode == "guided" else self._STRICT_THRESHOLD
        if mode == "strict" and self._is_definition_query(query):
            # Definition-style queries are often semantically relevant even when lexical overlap is noisy.
            threshold = min(threshold, 0.50)
        source_scoped = bool((request_metadata or {}).get("source_id_filter"))

        best_score = max((c.score for c in context_chunks), default=0.0)
        has_context_signal = self._has_context_signal(query, context_chunks, threshold)
        can_answer = self._can_answer_for_mode(
            mode,
            best_score,
            threshold,
            has_context_signal,
            source_scoped=source_scoped,
            has_chunks=bool(context_chunks),
        )
        if not can_answer:
            return ReasoningResult(
                answer_text=(
                    "The indexed documents do not contain enough relevant information for this request "
                    f"(best match score: {best_score:.4f}, threshold: {threshold:.2f}, mode: {mode}). "
                    "Please index sources that cover this topic or ask a question closer to the indexed content."
                ),
                structured={
                    "answer": "Not found in indexed documents.",
                    "confidence": "low",
                    "rationale": "No chunk scored above threshold.",
                    "reasoning_mode": mode,
                    "threshold": threshold,
                    "best_score": best_score,
                },
                citations=citations,
            )

        context_text = "\n\n".join(
            f"[source={self._source_label(chunk.metadata)} page={chunk.metadata.get('page')} score={chunk.score:.4f}] {chunk.content}"
            for chunk in context_chunks
        )

        system_prompt = self._build_system_prompt(query=query, mode=mode, query_profile=query_profile)

        completion = self.client.chat.completions.create(
            model=settings.chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nContext:\n{context_text}",
                },
            ],
            temperature=0.1,
            timeout=settings.request_timeout_seconds,
        )

        raw = completion.choices[0].message.content or '{"answer":"I do not know.","confidence":"low","rationale":"No output."}'
        parsed = self._safe_parse(raw)

        # If the model still refuses despite strong retrieval signal, provide an
        # extractive fallback from top chunks to avoid false negatives.
        model_answer = self._normalize_answer_text(parsed.get("answer"))
        fallback_allowed = self._fallback_allowed_for_mode(
            mode,
            best_score,
            threshold,
            has_context_signal,
            source_scoped=source_scoped,
            has_chunks=bool(context_chunks),
        )
        if self._needs_fallback(model_answer) and fallback_allowed:
            fallback = self._fallback_answer(query, context_chunks, query_profile)
            if fallback:
                parsed["answer"] = fallback
                parsed["confidence"] = "medium"
                parsed["rationale"] = (
                    "Answer built from directly matching retrieved passages because model response was overly strict."
                )

        parsed.setdefault("reasoning_mode", mode)
        parsed.setdefault("query_profile", query_profile)
        parsed.setdefault("threshold", threshold)
        parsed.setdefault("best_score", best_score)

        return ReasoningResult(
            answer_text=self._normalize_answer_text(parsed.get("answer"), default="I do not know."),
            structured=parsed,
            citations=citations,
        )

    def _resolve_reasoning_mode(self, query: str, request_metadata: dict) -> str:
        requested = str(request_metadata.get("reasoning_mode", "auto")).strip().lower()
        if requested in {"strict", "guided"}:
            return requested
        if requested not in self._VALID_MODES:
            requested = "auto"

        if self._is_structural_query(query):
            return "strict"
        if self._is_table_lookup_query(query):
            return "strict"
        if self._is_solve_query(query):
            return "guided"
        return "strict"

    def _can_answer_for_mode(
        self,
        mode: str,
        best_score: float,
        threshold: float,
        has_context_signal: bool,
        *,
        source_scoped: bool,
        has_chunks: bool,
    ) -> bool:
        if mode == "strict":
            if source_scoped and has_chunks and best_score >= 0.30:
                return True
            return has_context_signal and best_score >= (threshold - 0.02)
        if mode == "guided":
            if source_scoped and has_chunks:
                return has_context_signal or best_score >= 0.30
            return has_context_signal or best_score >= threshold
        return has_context_signal and best_score >= threshold

    def _fallback_allowed_for_mode(
        self,
        mode: str,
        best_score: float,
        threshold: float,
        has_context_signal: bool,
        *,
        source_scoped: bool,
        has_chunks: bool,
    ) -> bool:
        if mode == "strict":
            if source_scoped and has_chunks and best_score >= 0.30:
                return True
            return has_context_signal and best_score >= (threshold - 0.03)
        if mode == "guided":
            if source_scoped and has_chunks:
                return has_context_signal or best_score >= 0.28
            return has_context_signal or best_score >= (threshold - 0.05)
        return has_context_signal

    def _infer_query_profile(self, query: str) -> str:
        lower = query.lower().strip()
        if self._is_mcq_query(query):
            return "mcq"
        if self._is_structural_query(query):
            return "structural"
        if self._is_table_lookup_query(query):
            return "table"
        if self._is_solve_query(query):
            return "solve"
        if lower.startswith(self._FACTOID_PREFIXES):
            return "factoid"
        return "general"

    def _is_structural_query(self, query: str) -> bool:
        lower = query.lower()
        return any(keyword in lower for keyword in self._STRUCTURAL_KEYWORDS)

    def _is_solve_query(self, query: str) -> bool:
        lower = query.lower()
        if any(keyword in lower for keyword in self._SOLVE_KEYWORDS):
            return True
        return "?" in query and any(op in query for op in ["=", ">", "<", "+", "-", "*", "/", "^"])

    def _build_system_prompt(self, query: str, mode: str, query_profile: str) -> str:
        if query_profile == "mcq":
            if mode == "guided":
                return (
                    "You are a guided MCQ-focused RAG assistant. "
                    "Use the provided context first. "
                    "If the context includes a self-contained question with options (A/B/C/D), "
                    "you may solve it using standard domain principles inferred from the question itself, "
                    "even when an explicit solved line is not present. "
                    "Choose one option explicitly and provide a short rationale tied to the extracted question text. "
                    "Output format inside JSON answer must begin with: 'Correct option: <letter>'. "
                    "Return valid JSON with keys: answer, confidence, rationale."
                )
            return (
                "You are a strict MCQ-focused RAG assistant. "
                "Use ONLY the provided context. "
                "If options (A/B/C/D) are present, choose one option explicitly and provide a short reason grounded in context. "
                "If context is insufficient, say so clearly instead of guessing. "
                "Output format inside JSON answer must begin with: 'Correct option: <letter>'. "
                "Return valid JSON with keys: answer, confidence, rationale."
            )

        if query_profile == "solve" and mode == "strict":
            return (
                "You are a strict numerical problem solver. "
                "Use ONLY the provided context/question text and compute the answer directly. "
                "Do not refuse if the problem statement contains all needed values. "
                "If the question is self-contained, calculate the result step by step and return the answer in this order: "
                "1) Given values, 2) Method/formula, 3) Calculation steps, 4) Final answer. "
                "If a value is truly missing, state exactly what is missing. "
                "Return valid JSON with keys: answer, confidence, rationale."
            )

        if query_profile == "structural":
            return (
                "You are a strict RAG assistant. You ONLY answer using the provided context. "
                "The user asks for document structure. Extract headings, chapter titles, section names, and TOC lines. "
                "List all discovered structural items in bullets or numbering. "
                "If none exist in context, state that clearly. "
                "Do not use external knowledge. "
                "Return valid JSON with keys: answer, confidence, rationale."
            )

        if query_profile == "table":
            return (
                "You are a strict RAG assistant specialized in table and reference-row lookup. "
                "Use ONLY the provided context. "
                "The user is asking for an exact table-style entry such as symbol, dimensions, unit, remarks, or a physical quantity row. "
                "Find the closest matching row or lines and return the answer in a compact structured format. "
                "If the row is partially noisy from OCR, reconstruct it conservatively from nearby matching text. "
                "Do not use external knowledge. Do not answer with unrelated rows that merely share one word. "
                "Return valid JSON with keys: answer, confidence, rationale."
            )

        if query_profile == "factoid":
            return (
                "You are a strict RAG assistant specialized in exact fact lookup. "
                "Use ONLY the provided context. "
                "Answer directly and concisely when the fact is present. "
                "For 'when' questions, return the exact year/date only if available in context. "
                "For 'where' questions, return the place/entity phrase only. "
                "For 'who' questions, return the person/entity only. "
                "Do not say information is missing if the fact appears in the retrieved text, even if the wording is noisy. "
                "Do not use external knowledge. "
                "Return valid JSON with keys: answer, confidence, rationale."
            )

        if mode == "guided":
            return (
                "You are a guided strict-plus-inference RAG assistant. "
                "You MUST rely only on the provided context chunks, the extracted question text, and citations. "
                "Do NOT use external knowledge that is unrelated to the question or context. "
                "If similar solved examples are present, use them as support. "
                "If no similar example is present but the question is self-contained, solve it directly from the given values and standard formulas implied by the question. "
                "Always structure the answer in this order: "
                "1) Given values, "
                "2) Relevant formula/method, "
                "3) Step-by-step solution, "
                "4) Final answer, "
                "5) Citation summary listing source and page numbers used. "
                "If a required value is truly missing, say exactly what is missing. "
                "Do not use raw LaTeX commands; write fractions as (a/b) and powers as x^(2). "
                "Return valid JSON with keys: answer, confidence, rationale."
            )

        return (
            "You are a strict RAG assistant. You ONLY answer using the provided context chunks. "
            "Do NOT use external or general knowledge. "
            "If the answer is not in context, say that the indexed documents do not contain enough information. "
            "When answer is present, provide a clear structured response and preserve source grounding. "
            "Do not use raw LaTeX commands; write fractions as (a/b) and powers as x^(2). "
            "Return valid JSON with keys: answer, confidence, rationale."
        )

    def _soft_relevance_pass(self, query: str, context_chunks: List[RetrievalChunk], threshold: float) -> bool:
        if not context_chunks:
            return False

        query_terms = self._tokenize(query)
        if not query_terms:
            return False

        # Main soft pass: top chunks only slightly below threshold with decent lexical overlap.
        near_threshold = threshold - 0.06
        strong = [c for c in context_chunks[:5] if c.score >= near_threshold]
        if len(strong) >= 2:
            overlap_scores = []
            for chunk in strong:
                chunk_terms = self._tokenize(chunk.content)
                if not chunk_terms:
                    continue
                overlap_scores.append(len(query_terms.intersection(chunk_terms)) / max(len(query_terms), 1))
            if overlap_scores and max(overlap_scores) >= 0.18:
                return True

        # Factoid fallback: allow "where/who/when" questions when lexical/entity overlap is strong
        # even if vector score is modest (common in OCR-heavy textbook sidebars).
        if self._is_factoid_query(query):
            top = context_chunks[:5]
            for chunk in top:
                if chunk.score < 0.50:
                    continue
                chunk_terms = self._tokenize(chunk.content)
                if not chunk_terms:
                    continue
                overlap = len(query_terms.intersection(chunk_terms)) / max(len(query_terms), 1)
                if overlap >= 0.40:
                    return True

        return False

    def _has_context_signal(self, query: str, context_chunks: List[RetrievalChunk], threshold: float) -> bool:
        if not context_chunks:
            return False

        if self._soft_relevance_pass(query, context_chunks, threshold):
            return True

        query_terms = self._query_keywords(query)
        if not query_terms:
            return False

        query_phrase = " ".join(query_terms)
        top = context_chunks[:8]
        for chunk in top:
            content_lower = chunk.content.lower()
            if query_phrase and query_phrase in content_lower and chunk.score >= 0.45:
                return True
            chunk_terms = self._tokenize(chunk.content)
            overlap = len(query_terms.intersection(chunk_terms)) / max(len(query_terms), 1)
            if (chunk.score >= 0.42 and overlap >= 0.20) or (chunk.score >= 0.50 and overlap >= 0.12):
                return True

        if context_chunks[0].score >= max(0.50, threshold - 0.08):
            return True

        return False

    def _fallback_answer(self, query: str, context_chunks: List[RetrievalChunk], query_profile: str) -> str:
        if query_profile == "mcq":
            mcq_answer = self._mcq_option_fallback(query, context_chunks)
            if mcq_answer:
                return mcq_answer
        if query_profile == "table":
            table_answer = self._table_lookup_fallback(query, context_chunks)
            if table_answer:
                return table_answer
        if query_profile == "factoid":
            factoid_answer = self._factoid_fallback(query, context_chunks)
            if factoid_answer:
                return factoid_answer
        return self._extractive_fallback(query, context_chunks)

    def _query_keywords(self, query: str) -> set[str]:
        terms = self._tokenize(query)
        return {t for t in terms if t not in self._STOPWORDS and len(t) > 1}

    def _extractive_fallback(self, query: str, context_chunks: List[RetrievalChunk]) -> str:
        query_terms = self._query_keywords(query)
        if not query_terms:
            return ""

        scored_sentences: list[tuple[float, str, int | None]] = []
        for chunk in context_chunks[:8]:
            sentences = re.split(r"(?<=[.!?])\s+", chunk.content.strip())
            for sentence in sentences:
                cleaned = sentence.strip()
                if len(cleaned) < 20:
                    continue
                sent_terms = self._tokenize(cleaned)
                if not sent_terms:
                    continue
                overlap = len(query_terms.intersection(sent_terms)) / max(len(query_terms), 1)
                score = (0.65 * chunk.score) + (0.35 * overlap)
                if overlap >= 0.20:
                    scored_sentences.append((score, cleaned, chunk.metadata.get("page")))

        if not scored_sentences:
            return ""

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top = self._deduplicate_scored_sentences(scored_sentences)[:2]
        lines = []
        for _, sent, page in top:
            page_hint = f" (page {page})" if page else ""
            lines.append(f"- {sent}{page_hint}")

        return "Based on retrieved context, the relevant information is:\n" + "\n".join(lines)

    def _table_lookup_fallback(self, query: str, context_chunks: List[RetrievalChunk]) -> str:
        target = self._table_lookup_target(query)
        if not target:
            return ""

        target_terms = self._tokenize(target)
        candidates: list[tuple[float, str, int | None]] = []
        for chunk in context_chunks[:10]:
            text = chunk.content.replace("\r", "")
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if len(lines) <= 1:
                lines = self._window_matches(text, target)

            for line in lines:
                line_lower = line.lower()
                if target not in line_lower and not all(term in line_lower for term in target_terms):
                    continue
                line_terms = self._tokenize(line)
                overlap = len(target_terms.intersection(line_terms)) / max(len(target_terms), 1)
                if overlap < 0.5:
                    continue
                score = (0.7 * chunk.score) + (0.3 * overlap)
                candidates.append((score, line, chunk.metadata.get("page")))

        if not candidates:
            return ""

        best_lines = self._deduplicate_scored_sentences(candidates)[:2]
        page = best_lines[0][2]
        page_hint = f" (page {page})" if page else ""
        if len(best_lines) == 1:
            return f"The closest matching table entry for '{target}' is:\n- {best_lines[0][1]}{page_hint}"
        rendered = "\n".join(f"- {line}" for _, line, _ in best_lines)
        return f"The closest matching table entries for '{target}' are{page_hint}:\n{rendered}"

    def _factoid_fallback(self, query: str, context_chunks: List[RetrievalChunk]) -> str:
        query_terms = self._query_keywords(query)
        if not query_terms:
            return ""

        intent = self._factoid_intent(query)
        if intent == "when":
            temporal = self._factoid_temporal_fallback(query_terms, context_chunks)
            if temporal:
                return temporal

        candidates: list[tuple[float, str, int | None]] = []
        for chunk in context_chunks[:8]:
            for sentence in re.split(r"(?<=[.!?])\s+", chunk.content.strip()):
                cleaned = sentence.strip()
                if len(cleaned) < 15:
                    continue
                sent_terms = self._tokenize(cleaned)
                overlap = len(query_terms.intersection(sent_terms)) / max(len(query_terms), 1)
                if overlap < 0.30:
                    continue
                score = (0.6 * chunk.score) + (0.4 * overlap)
                candidates.append((score, cleaned, chunk.metadata.get("page")))

        if not candidates:
            return ""
        best = self._deduplicate_scored_sentences(candidates)[0]
        page_hint = f" (page {best[2]})" if best[2] else ""
        return f"Based on retrieved context: {best[1]}{page_hint}"

    def _factoid_intent(self, query: str) -> str:
        lower = query.lower().strip()
        if lower.startswith("when"):
            return "when"
        if lower.startswith("where"):
            return "where"
        if lower.startswith("who"):
            return "who"
        return "other"

    def _factoid_temporal_fallback(self, query_terms: set[str], context_chunks: List[RetrievalChunk]) -> str:
        year_re = re.compile(r"\b(1[6-9]\d{2}|20\d{2})\b")
        best: tuple[float, str, int | None] | None = None
        action_query_terms = {t for t in query_terms if t in self._TEMPORAL_ACTION_TERMS}

        for chunk in context_chunks[:10]:
            text = chunk.content
            sentences = re.split(r"(?<=[.!?])\s+", text.strip())
            if len(sentences) <= 1:
                sentences = [line.strip() for line in text.splitlines() if line.strip()]

            for sentence in sentences:
                cleaned = sentence.strip()
                if len(cleaned) < 8:
                    continue
                year_matches = list(year_re.finditer(cleaned))
                if not year_matches:
                    continue

                sent_terms = self._tokenize(cleaned)
                overlap = len(query_terms.intersection(sent_terms)) / max(len(query_terms), 1)
                action_in_sentence = any(
                    self._has_term_variant(cleaned.lower(), action_term) for action_term in action_query_terms
                )
                action_adjust = 0.18 if action_in_sentence else (-0.12 if action_query_terms else 0.0)
                event_style_bonus = 0.08 if re.search(r"\b(?:in|on|during|by|around|from)\s+(1[6-9]\d{2}|20\d{2})\b", cleaned.lower()) else 0.0
                score = (0.58 * chunk.score) + (0.34 * overlap) + action_adjust + event_style_bonus
                selected_year = self._select_relevant_year(cleaned, year_matches, query_terms)

                if best is None or score > best[0]:
                    best = (score, selected_year, chunk.metadata.get("page"))

        if best is None:
            return ""

        page_hint = f" (page {best[2]})" if best[2] else ""
        return f"Based on retrieved context, the answer is: {best[1]}{page_hint}"

    def _select_relevant_year(self, sentence: str, year_matches: list[re.Match[str]], query_terms: set[str]) -> str:
        if len(year_matches) == 1:
            return year_matches[0].group(1)

        lowered = sentence.lower()
        event_style = list(re.finditer(r"\b(?:in|on|during|by|around|from)\s+(1[6-9]\d{2}|20\d{2})\b", lowered))
        action_terms = [
            t for t in query_terms if t in self._TEMPORAL_ACTION_TERMS and self._has_term_variant(lowered, t)
        ]

        if event_style and not action_terms:
            return event_style[0].group(1)

        anchor_terms = action_terms
        if not anchor_terms:
            anchor_terms = [t for t in query_terms if len(t) >= 4 and t in lowered]
        anchor_positions: list[int] = []
        for term in anchor_terms:
            for match in re.finditer(rf"\b{re.escape(term[:5])}\w*\b", lowered):
                anchor_positions.append(match.start())

        if not anchor_positions:
            # In biographies/date ranges like "(1736-1806) ... In 1776 ...",
            # later years are usually event years rather than birth-year ranges.
            if event_style:
                return event_style[0].group(1)
            return year_matches[-1].group(1)

        best_match = min(
            year_matches,
            key=lambda m: min(abs(m.start() - pos) for pos in anchor_positions),
        )
        return best_match.group(1)

    def _has_term_variant(self, text_lower: str, term: str) -> bool:
        stem = re.escape(term[:5])
        return re.search(rf"\b{stem}\w*\b", text_lower) is not None

    def _deduplicate_scored_sentences(self, items: list[tuple[float, str, int | None]]) -> list[tuple[float, str, int | None]]:
        items.sort(key=lambda x: x[0], reverse=True)
        result: list[tuple[float, str, int | None]] = []
        seen: set[tuple[str, int | None]] = set()
        for item in items:
            key = (item[1], item[2])
            if key in seen:
                continue
            seen.add(key)
            result.append(item)
        return result

    def _is_refusal_answer(self, text: str) -> bool:
        if not text:
            return False
        lower = text.lower()
        refusal_markers = [
            "do not contain enough",
            "not found in indexed",
            "i do not know",
            "insufficient information",
            "cannot determine from the provided context",
            "explain your answer",
            "only provide the problem statement",
            "required magnitudes cannot be determined",
            "do not contain the calculated values",
            "cannot be determined from the provided context",
        ]
        return any(marker in lower for marker in refusal_markers)

    def _needs_fallback(self, text: str) -> bool:
        if not text:
            return True
        lower = text.strip().lower()
        if lower in {"none", "null", "n/a", "na"}:
            return True
        if lower.endswith("?") and len(lower) < 120:
            return True
        return self._is_refusal_answer(text)

    def _is_mcq_query(self, query: str) -> bool:
        lower = query.lower()
        if any(hint in lower for hint in self._MCQ_HINTS):
            return True
        return ("which" in lower and "option" in lower) or ("correct" in lower and "answer" in lower)

    def _mcq_option_fallback(self, query: str, context_chunks: List[RetrievalChunk]) -> str:
        if not context_chunks:
            return ""

        option_pattern = re.compile(r"\(([A-D])\)\s*([^\n\r]+)")
        options: dict[str, str] = {}
        for chunk in context_chunks[:6]:
            for match in option_pattern.finditer(chunk.content):
                letter = match.group(1)
                text = " ".join(match.group(2).split())
                if letter not in options and text:
                    options[letter] = text

        if not options:
            return ""

        # Conservative fallback: do not guess option if evidence is weak.
        top = context_chunks[0]
        if top.score < 0.40:
            rendered = "; ".join(f"({k}) {v}" for k, v in sorted(options.items()))
            return (
                "The image text includes options but retrieved evidence is not strong enough to pick one confidently. "
                f"Extracted options: {rendered}."
            )

        # If retrieval signal is reasonable, return the highest-overlap option with query terms.
        query_terms = self._query_keywords(query)
        if not query_terms:
            query_terms = {"correct", "answer", "option"}

        best_letter = ""
        best_score = -1.0
        for letter, text in options.items():
            terms = self._tokenize(text)
            overlap = len(query_terms.intersection(terms)) / max(len(query_terms), 1)
            score = (0.75 * top.score) + (0.25 * overlap)
            if score > best_score:
                best_score = score
                best_letter = letter

        if not best_letter:
            return ""
        return f"Correct option: {best_letter}."

    def _normalize_answer_text(self, value: object, default: str = "") -> str:
        if value is None:
            return default
        text = str(value).strip()
        if not text or text.lower() in {"none", "null"}:
            return default
        return text

    def _source_label(self, metadata: dict) -> str:
        label = metadata.get("original_name") or metadata.get("file_name")
        if label:
            return str(label)
        return str(metadata.get("source_id") or "unknown-source")

    def _is_table_lookup_query(self, query: str) -> bool:
        lower = query.lower()
        return any(term in lower for term in self._TABLE_LOOKUP_TERMS)

    def _table_lookup_target(self, query: str) -> str:
        lower = query.lower().strip()
        match = re.search(r"physical quantity\s+(.+?)(?:\?|$)", lower)
        if match:
            return match.group(1).strip()
        cleaned = re.sub(r"[^a-z0-9\s]", " ", lower)
        tokens = [token for token in cleaned.split() if token not in self._STOPWORDS]
        if not tokens:
            return ""
        return tokens[-1]

    def _window_matches(self, text: str, target: str) -> list[str]:
        lower = text.lower()
        matches: list[str] = []
        start = 0
        while True:
            idx = lower.find(target, start)
            if idx == -1:
                break
            window_start = max(0, idx - 60)
            window_end = min(len(text), idx + 180)
            matches.append(" ".join(text[window_start:window_end].split()))
            start = idx + len(target)
        return matches

    def _tokenize(self, text: str) -> set[str]:
        tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
        expanded = set(tokens)
        for token in tokens:
            # Add simple singular variants to improve matching (e.g., transformer/transformers).
            if token.endswith("es") and len(token) > 4:
                expanded.add(token[:-2])
            elif token.endswith("s") and len(token) > 3:
                expanded.add(token[:-1])
        return expanded

    def _is_definition_query(self, query: str) -> bool:
        lower = query.lower().strip()
        return any(lower.startswith(prefix) for prefix in self._DEFINITION_PREFIXES)

    def _is_factoid_query(self, query: str) -> bool:
        normalized = query.lower().strip()
        return normalized.startswith(self._FACTOID_PREFIXES)

    def _safe_parse(self, content: str) -> dict:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {
                "answer": content.strip(),
                "confidence": "unknown",
                "rationale": "Model output was plain text, wrapped into JSON.",
            }
