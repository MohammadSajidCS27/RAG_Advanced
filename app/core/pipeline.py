from dataclasses import asdict
from typing import List

from app.core.types import PipelineTrace
from app.generation.registry import build_output_generators
from app.models.schemas import OutputType, ProcessResponse, RetrievalChunk
from app.reasoning.llm_reasoner import OpenAIReasoner
from app.retrieval.qdrant_retriever import QdrantRetriever

_STRUCTURAL_EXPANSIONS: dict[str, str] = {
    "table of contents": "chapters sections headings chapter section heading outline contents index part",
    "toc":               "chapters sections headings chapter section heading outline contents index part",
    "chapters":          "chapter section heading part outline table of contents",
    "sections":          "section chapter heading outline table of contents",
    "outline":           "chapter section heading outline table of contents structure",
    "index":             "index glossary appendix contents",
    "summary":           "overview introduction abstract conclusion summary",
}

_SOLVE_EXPANSIONS: dict[str, str] = {
    "solve": "solved example worked example method steps formula derivation numerical",
    "find": "solve method steps formula example numerical",
    "calculate": "solve method steps formula example numerical",
    "determine": "solve method steps formula example numerical",
    "derive": "derivation method steps formula example",
    "given": "using formula steps solved example method",
    "numerical": "solved example method steps formula",
}

_FACTOID_HINTS = {"where", "who", "when", "which", "what"}
_TABLE_HINTS = {"symbol", "dimension", "dimensions", "unit", "remarks", "physical quantity", "si unit"}
_MCQ_HINTS = {
    "correct option",
    "correct answer",
    "right option",
    "right answer",
    "which option",
    "choose the correct",
}
_LOW_INFO_QUERY_PHRASES = {
    "which is the correct answer",
    "which is correct answer",
    "correct answer",
    "correct option",
    "right option",
    "right answer",
    "choose the correct",
}


class SyncPipeline:
    """Single-request pipeline keeps today synchronous and tomorrow async-ready."""

    def __init__(self) -> None:
        self.retriever = QdrantRetriever()
        self.reasoner = OpenAIReasoner()
        self.generators = build_output_generators()

    def index_payload(self, payload) -> dict:
        return self.retriever.index(payload)

    def _classify_query_profile(self, query: str) -> str:
        lower = query.lower().strip()
        if any(key in lower for key in _MCQ_HINTS):
            return "mcq"
        if any(key in lower for key in _STRUCTURAL_EXPANSIONS):
            return "structural"
        if any(hint in lower for hint in _TABLE_HINTS):
            return "table"
        if any(hint in lower for hint in _SOLVE_EXPANSIONS):
            return "solve"
        if lower.startswith(tuple(_FACTOID_HINTS)):
            return "factoid"
        return "general"

    def _query_top_k(self, profile: str, default_top_k: int) -> int:
        if profile == "table":
            return max(default_top_k, 12)
        if profile == "factoid":
            return max(default_top_k, 10)
        if profile == "solve":
            return max(default_top_k, 20)
        if profile == "structural":
            return max(default_top_k, 16)
        return default_top_k

    def _expand_query(self, query: str) -> str:
        lower = query.lower().strip()
        for key, expansion in _STRUCTURAL_EXPANSIONS.items():
            if key in lower:
                return f"{query} {expansion}"
        if any(hint in lower for hint in _TABLE_HINTS):
            return (
                f"{query} table row symbol dimensions dimension unit remarks physical quantity definition"
            )
        if lower.startswith(tuple(_FACTOID_HINTS)):
            return f"{query} biography fact definition exact statement"
        for key, expansion in _SOLVE_EXPANSIONS.items():
            if key in lower:
                return f"{query} {expansion}"
        return query

    def _deduplicate_chunks(self, chunks: List[RetrievalChunk]) -> List[RetrievalChunk]:
        seen: set[str] = set()
        result: List[RetrievalChunk] = []
        for chunk in chunks:
            if chunk.content not in seen:
                seen.add(chunk.content)
                result.append(chunk)
        return result

    def _max_score(self, chunks: List[RetrievalChunk]) -> float:
        return max((c.score for c in chunks), default=0.0)

    def _is_low_information_query(self, query: str) -> bool:
        lower = query.lower().strip()
        if any(phrase in lower for phrase in _LOW_INFO_QUERY_PHRASES):
            return True
        alnum_terms = [t for t in lower.replace("?", " ").split() if t.isalpha()]
        return len(alnum_terms) <= 5

    def _local_hint_text(self, chunks: List[RetrievalChunk], max_chars: int = 260) -> str:
        if not chunks:
            return ""
        hint = " ".join(chunks[0].content.split())
        if len(hint) > max_chars:
            return hint[:max_chars]
        return hint

    def run(self, query: str, output_type: OutputType, top_k: int, request_metadata: dict) -> ProcessResponse:
        request_metadata = dict(request_metadata or {})
        request_metadata.setdefault("query", query)
        request_metadata.setdefault("reasoning_mode", "auto")
        query_profile = self._classify_query_profile(query)
        request_metadata.setdefault("query_profile", query_profile)
        reasoning_mode = str(request_metadata.get("reasoning_mode", "auto")).lower()
        allow_global_fallback = bool(request_metadata.get("allow_global_fallback", True))
        source_id_filter = str(request_metadata.get("source_id_filter") or "").strip() or None
        effective_top_k = self._query_top_k(query_profile, top_k)

        trace = PipelineTrace(
            cpu_heavy_steps=["embedding", "llm-reasoning"],
            io_heavy_steps=["qdrant-search", "llm-api-call"],
            notes=[
                "Synchronous request/response execution.",
                f"reasoning_mode={request_metadata.get('reasoning_mode', 'auto')}",
                f"query_profile={query_profile}",
                f"effective_top_k={effective_top_k}",
                f"source_id_filter={source_id_filter or 'none'}",
                f"allow_global_fallback={allow_global_fallback}",
                "TODO(async): split stage boundaries into background jobs later.",
            ],
        )

        chunks = self.retriever.retrieve(query=query, top_k=effective_top_k, source_id_filter=source_id_filter)

        expanded_query = self._expand_query(query)
        if expanded_query != query:
            extra_chunks = self.retriever.retrieve(
                query=expanded_query,
                top_k=effective_top_k,
                source_id_filter=source_id_filter,
            )
            chunks = self._deduplicate_chunks(chunks + extra_chunks)[:effective_top_k]

        # If user asked about a newly-ingested source (e.g., image OCR) and local
        # evidence is weak, guided/auto modes can enrich context from full corpus.
        if source_id_filter and allow_global_fallback and reasoning_mode != "strict":
            local_best = self._max_score(chunks)
            low_local_signal = (local_best < 0.45) or (len(chunks) < max(4, effective_top_k // 3))
            if low_local_signal:
                global_query = query
                if self._is_low_information_query(query):
                    local_hint = self._local_hint_text(chunks)
                    if local_hint:
                        global_query = f"{query} {local_hint}"
                        trace.notes.append("global_query_enriched_with_local_hint=True")

                global_chunks = self.retriever.retrieve(query=global_query, top_k=effective_top_k, source_id_filter=None)
                if expanded_query != query:
                    expanded_global_query = self._expand_query(global_query)
                    global_extra = self.retriever.retrieve(
                        query=expanded_global_query,
                        top_k=effective_top_k,
                        source_id_filter=None,
                    )
                    global_chunks = self._deduplicate_chunks(global_chunks + global_extra)
                chunks = self._deduplicate_chunks(chunks + global_chunks)[:effective_top_k]
                trace.notes.append(
                    f"broadened_to_global=True (local_best={local_best:.4f}, local_chunks={len(chunks)})"
                )

        reasoning = self.reasoner.answer(query=query, context_chunks=chunks, request_metadata=request_metadata)

        generator = self.generators.get(output_type)
        if not generator:
            raise ValueError(f"No generator registered for output type: {output_type}")

        output = generator.generate(reasoning, request_metadata=request_metadata)
        return ProcessResponse(
            output_type=output_type,
            output=output,
            citations=reasoning.citations,
            trace=asdict(trace),
        )
