from app.core.interfaces import Ingestor
from app.core.types import NormalizedPayload
from app.utils.chunking import split_text


class TextIngestor(Ingestor):
    """Text ingestion is the reference path used by all other adapters."""

    def ingest(self, *, text: str, source_id: str, metadata: dict | None = None, **kwargs) -> NormalizedPayload:
        chunks = split_text(text)
        return NormalizedPayload(
            source_type="text",
            source_id=source_id,
            chunks=chunks,
            metadata=metadata or {},
        )
