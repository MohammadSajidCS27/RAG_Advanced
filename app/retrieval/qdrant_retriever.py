from __future__ import annotations

import re
from typing import Dict, List
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from app.config import settings
from app.core.interfaces import Retriever
from app.core.types import NormalizedPayload
from app.models.schemas import RetrievalChunk
from app.retrieval.embedder import OpenAIEmbedder


class QdrantRetriever(Retriever):
    """Qdrant storage contains vector + metadata only, never raw files."""

    def __init__(self, collection_name: str | None = None) -> None:
        self.collection_name = collection_name or settings.qdrant_collection
        self.client = QdrantClient(url=settings.qdrant_url, timeout=settings.request_timeout_seconds)
        self.embedder = OpenAIEmbedder()
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in existing:
            return

        probe_vector = self.embedder.embed_query("vector-size-probe")
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=len(probe_vector), distance=Distance.COSINE),
        )

    def count_indexed_chunks(self) -> int:
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def count_chunks_for_source(self, source_id: str) -> int:
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            return 0
        source_filter = Filter(
            must=[FieldCondition(key="source_id", match=MatchValue(value=source_id))]
        )
        return int(
            self.client.count(
                collection_name=self.collection_name,
                count_filter=source_filter,
                exact=True,
            ).count
        )

    def reset_collection(self) -> None:
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in existing:
            self.client.delete_collection(collection_name=self.collection_name)
        self._ensure_collection()

    def index(self, payload: NormalizedPayload) -> Dict[str, int]:
        batch_size = max(1, settings.max_chunks_per_request)
        total_indexed = 0

        for offset in range(0, len(payload.chunks), batch_size):
            texts = payload.chunks[offset : offset + batch_size]
            vectors = self.embedder.embed_texts(texts)

            points: List[PointStruct] = []
            for local_i, (chunk_text, vector) in enumerate(zip(texts, vectors, strict=True)):
                absolute_i = offset + local_i
                point_id = str(uuid4())
                per_chunk = payload.chunk_metadata[absolute_i] if absolute_i < len(payload.chunk_metadata) else {}
                points.append(
                    PointStruct(
                        id=point_id,
                        vector=vector,
                        payload={
                            "content": chunk_text,
                            "source_type": payload.source_type,
                            "source_id": payload.source_id,
                            "metadata": {**payload.metadata, **per_chunk},
                        },
                    )
                )

            if points:
                self.client.upsert(collection_name=self.collection_name, points=points)
                total_indexed += len(points)

        return {"indexed_chunks": total_indexed}

    def retrieve(self, query: str, top_k: int = 5, source_id_filter: str | None = None) -> List[RetrievalChunk]:
        query_vector = self.embedder.embed_query(query)
        initial_limit = max(top_k * 4, top_k)
        query_filter = None
        if source_id_filter:
            query_filter = Filter(
                must=[FieldCondition(key="source_id", match=MatchValue(value=source_id_filter))]
            )
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=initial_limit,
            query_filter=query_filter,
            with_payload=True,
        )

        chunks: List[RetrievalChunk] = []
        for point in results.points:
            payload = point.payload or {}
            chunks.append(
                RetrievalChunk(
                    id=str(point.id),
                    content=str(payload.get("content", "")),
                    score=float(point.score or 0.0),
                    metadata={
                        "source_type": payload.get("source_type"),
                        "source_id": payload.get("source_id"),
                        **(payload.get("metadata") or {}),
                    },
                )
            )

        query_terms = self._tokenize(query)
        reranked = sorted(
            chunks,
            key=lambda c: self._hybrid_score(c.score, query_terms, c.content),
            reverse=True,
        )
        return reranked[:top_k]

    def _hybrid_score(self, vector_score: float, query_terms: set[str], content: str) -> float:
        if not query_terms:
            return vector_score
        content_terms = self._tokenize(content)
        overlap = len(query_terms.intersection(content_terms))
        lexical_score = overlap / max(len(query_terms), 1)
        return (0.82 * vector_score) + (0.18 * lexical_score)

    def _tokenize(self, text: str) -> set[str]:
        return set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
