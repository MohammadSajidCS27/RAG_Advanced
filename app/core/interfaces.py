from abc import ABC, abstractmethod
from typing import Dict, List

from app.core.types import NormalizedPayload, ReasoningResult
from app.models.schemas import OutputType, RetrievalChunk


class Ingestor(ABC):
    @abstractmethod
    def ingest(self, **kwargs) -> NormalizedPayload:
        """Convert source data into normalized chunks for indexing."""


class Retriever(ABC):
    @abstractmethod
    def index(self, payload: NormalizedPayload) -> Dict[str, int]:
        """Persist embeddings and metadata only."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5, source_id_filter: str | None = None) -> List[RetrievalChunk]:
        """Return top-K semantically relevant chunks."""


class Reasoner(ABC):
    @abstractmethod
    def answer(self, query: str, context_chunks: List[RetrievalChunk], request_metadata: dict | None = None) -> ReasoningResult:
        """Synthesize answer from retrieved context only."""


class OutputGenerator(ABC):
    @abstractmethod
    def supports(self) -> OutputType:
        """Return output type handled by this generator."""

    @abstractmethod
    def generate(self, result: ReasoningResult, request_metadata: dict) -> object:
        """Render reasoning result into final modality output."""
