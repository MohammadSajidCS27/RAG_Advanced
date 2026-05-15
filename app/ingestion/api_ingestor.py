import json

import requests

from app.core.interfaces import Ingestor
from app.core.types import NormalizedPayload
from app.utils.chunking import split_text


class ApiIngestor(Ingestor):
    """External API responses become chunked knowledge without coupling to retrieval."""

    def ingest(
        self,
        *,
        url: str,
        method: str,
        headers: dict | None,
        payload: dict | None,
        source_id: str,
        metadata: dict | None = None,
        **kwargs,
    ) -> NormalizedPayload:
        response = requests.request(method=method.upper(), url=url, headers=headers or {}, json=payload or {}, timeout=45)
        response.raise_for_status()

        try:
            body = response.json()
            serialized = json.dumps(body, default=str)
        except ValueError:
            serialized = response.text

        chunks = split_text(serialized)
        return NormalizedPayload(
            source_type="api",
            source_id=source_id,
            chunks=chunks,
            metadata={"url": url, "status_code": response.status_code, **(metadata or {})},
        )
