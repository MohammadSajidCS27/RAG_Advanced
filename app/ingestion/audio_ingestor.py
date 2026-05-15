from pathlib import Path

from openai import OpenAI

from app.config import settings
from app.core.interfaces import Ingestor
from app.core.types import NormalizedPayload
from app.utils.chunking import split_text


class AudioIngestor(Ingestor):
    """Speech-to-text transforms audio into normalized text chunks for RAG."""

    def __init__(self) -> None:
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url or None)

    def ingest(self, *, file_path: str, source_id: str, metadata: dict | None = None, **kwargs) -> NormalizedPayload:
        with open(file_path, "rb") as audio_file:
            transcript = self.client.audio.transcriptions.create(model=settings.stt_model, file=audio_file)
        text = transcript.text if hasattr(transcript, "text") else str(transcript)
        chunks = split_text(text)

        return NormalizedPayload(
            source_type="audio",
            source_id=source_id,
            chunks=chunks,
            metadata={"file_name": Path(file_path).name, "transcript": text[:500], **(metadata or {})},
        )
