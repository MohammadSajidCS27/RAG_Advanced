import hashlib
import json
import os
from pathlib import Path

from app.ingestion.pdf_ingestor import PdfIngestor
from app.retrieval.qdrant_retriever import QdrantRetriever


STATE_PATH = Path(__file__).parent / "data" / "uploads" / "index_state.json"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _load_state() -> dict:
    if not STATE_PATH.exists():
        return {}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


if __name__ == "__main__":
    pdf_path = Path(r"D:\UserData\z005a2zf\Documents\AI AGENTS\RAG_Advanced\Ebook-Agentic-AI.pdf")
    source_id = pdf_path.stem
    topic = source_id.replace("-", " ").replace("_", " ").lower()
    force_reindex = os.getenv("FORCE_REINDEX", "0") == "1"
    force_reset_collection = os.getenv("FORCE_RESET_COLLECTION", "0") == "1"

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    file_hash = _file_sha256(pdf_path)
    state = _load_state()
    previous_hash = state.get(source_id, {}).get("sha256")
    retriever = QdrantRetriever()
    source_chunks = retriever.count_chunks_for_source(source_id)

    if (
        (previous_hash == file_hash)
        and (source_chunks > 0)
        and (not force_reindex)
        and (not force_reset_collection)
    ):
        print("Index is up-to-date. No changes detected; skipping re-index.")
        print("Set FORCE_REINDEX=1 to rebuild anyway.")
        print("Set FORCE_RESET_COLLECTION=1 to clear old vectors and rebuild.")
        raise SystemExit(0)

    if (previous_hash == file_hash) and (source_chunks == 0) and (not force_reset_collection):
        print("File is unchanged but this source is missing in vectors; rebuilding index.")

    ingestor = PdfIngestor()

    if force_reset_collection:
        retriever.reset_collection()

    payload = ingestor.ingest(
        file_path=str(pdf_path),
        source_id=source_id,
        metadata={"topic": topic},
    )
    result = retriever.index(payload)
    state[source_id] = {
        "sha256": file_hash,
        "indexed_chunks": int(result.get("indexed_chunks", 0)),
        "pdf_path": str(pdf_path),
    }
    _save_state(state)
    print(f"Indexing complete: {result}")