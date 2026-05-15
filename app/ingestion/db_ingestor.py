import json
from typing import Any, Dict, List

from pymongo import MongoClient
from sqlalchemy import create_engine, text

from app.core.interfaces import Ingestor
from app.core.types import NormalizedPayload
from app.utils.chunking import split_text


class DatabaseIngestor(Ingestor):
    """Database ingestion converts row/document results into retrievable semantic chunks."""

    def ingest(
        self,
        *,
        source_kind: str,
        connection_uri: str,
        query: str,
        source_id: str,
        metadata: dict | None = None,
        **kwargs,
    ) -> NormalizedPayload:
        source_kind = source_kind.lower().strip()
        if source_kind == "sql":
            rows = self._run_sql(connection_uri, query)
        elif source_kind == "nosql":
            rows = self._run_nosql(connection_uri, query)
        else:
            raise ValueError("source_kind must be 'sql' or 'nosql'")

        combined = "\n".join(json.dumps(row, default=str) for row in rows)
        chunks = split_text(combined)
        return NormalizedPayload(
            source_type="database",
            source_id=source_id,
            chunks=chunks,
            metadata={"row_count": len(rows), "source_kind": source_kind, **(metadata or {})},
        )

    def _run_sql(self, connection_uri: str, query: str) -> List[Dict[str, Any]]:
        engine = create_engine(connection_uri)
        with engine.connect() as connection:
            result = connection.execute(text(query))
            return [dict(row._mapping) for row in result]

    def _run_nosql(self, connection_uri: str, query: str) -> List[Dict[str, Any]]:
        """For Mongo URI, query must be JSON: {"database":"db","collection":"c","filter":{...}}."""
        parsed = json.loads(query)
        client = MongoClient(connection_uri)
        db = client[parsed["database"]]
        collection = db[parsed["collection"]]
        filter_doc = parsed.get("filter", {})
        projection = parsed.get("projection")
        limit = int(parsed.get("limit", 100))
        docs = list(collection.find(filter_doc, projection).limit(limit))
        for doc in docs:
            doc["_id"] = str(doc.get("_id"))
        return docs
