import json
import shutil
from pathlib import Path

from app.ingestion.registry import build_ingestors
from app.models.schemas import InputType

REPO_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = REPO_ROOT / "data" / "uploads"
REGISTRY_PATH = UPLOAD_DIR / "registry.json"
FILE_INPUT_TYPES = {
    InputType.pdf,
    InputType.image,
    InputType.audio,
    InputType.video,
}


def ensure_storage() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    if not REGISTRY_PATH.exists():
        REGISTRY_PATH.write_text("[]", encoding="utf-8")


def load_registry() -> list[dict]:
    ensure_storage()
    try:
        raw = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []

    if not isinstance(raw, list):
        return []

    cleaned: list[dict] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        if not entry.get("source_id") or not entry.get("source_type") or not entry.get("stored_path"):
            continue
        cleaned.append(entry)
    return cleaned


def save_registry(entries: list[dict]) -> None:
    ensure_storage()
    REGISTRY_PATH.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def _unique_destination(original_name: str) -> Path:
    ensure_storage()
    base = Path(original_name).name or "upload.bin"
    candidate = UPLOAD_DIR / base
    stem = candidate.stem
    suffix = candidate.suffix
    counter = 1
    while candidate.exists():
        candidate = UPLOAD_DIR / f"{stem}_{counter}{suffix}"
        counter += 1
    return candidate


def register_local_file(file_path: str, source_type: str, source_id: str, original_name: str | None = None) -> dict:
    source_kind = InputType(source_type)
    if source_kind not in FILE_INPUT_TYPES:
        raise ValueError(f"Unsupported persisted source type: {source_type}")

    source = Path(file_path)
    if not source.exists():
        raise FileNotFoundError(file_path)

    destination = _unique_destination(original_name or source.name)
    shutil.copy2(source, destination)

    entry = {
        "source_id": source_id,
        "source_type": source_kind.value,
        "original_name": original_name or source.name,
        "stored_path": str(destination),
    }
    entries = load_registry()
    entries.append(entry)
    save_registry(entries)
    return entry


def register_upload_bytes(content: bytes, original_name: str, source_type: str, source_id: str) -> dict:
    source_kind = InputType(source_type)
    if source_kind not in FILE_INPUT_TYPES:
        raise ValueError(f"Unsupported persisted source type: {source_type}")

    destination = _unique_destination(original_name)
    destination.write_bytes(content)

    entry = {
        "source_id": source_id,
        "source_type": source_kind.value,
        "original_name": original_name,
        "stored_path": str(destination),
    }
    entries = load_registry()
    entries.append(entry)
    save_registry(entries)
    return entry


def maybe_auto_reindex_saved_sources(pipeline) -> dict | None:
    entries = load_registry()
    if not entries:
        return None
    if pipeline.retriever.count_indexed_chunks() > 0:
        return None
    return reindex_saved_sources(pipeline, rebuild=False)


def reindex_saved_sources(pipeline, rebuild: bool = False) -> dict:
    entries = load_registry()
    if rebuild:
        pipeline.retriever.reset_collection()

    ingestors = build_ingestors()
    indexed_sources = 0
    indexed_chunks = 0
    skipped_sources = 0
    failed_sources = 0
    failures: list[dict] = []

    for entry in entries:
        file_path = entry.get("stored_path")
        source_id = entry.get("source_id")
        source_type = entry.get("source_type")
        original_name = entry.get("original_name")
        if not file_path or not source_id or not source_type:
            skipped_sources += 1
            continue

        path = Path(file_path)
        if not path.exists():
            skipped_sources += 1
            continue

        try:
            input_type = InputType(source_type)
        except ValueError:
            skipped_sources += 1
            continue
        ingestor = ingestors.get(input_type)
        if ingestor is None:
            skipped_sources += 1
            continue

        try:
            payload = ingestor.ingest(
                file_path=str(path),
                source_id=source_id,
                metadata={"original_name": original_name, "reindexed": True},
            )
            result = pipeline.index_payload(payload)
            indexed_sources += 1
            indexed_chunks += int(result.get("indexed_chunks", 0))
        except Exception as exc:
            failed_sources += 1
            failures.append(
                {
                    "source_id": source_id,
                    "source_type": source_type,
                    "original_name": original_name,
                    "error": str(exc),
                }
            )

    return {
        "indexed_sources": indexed_sources,
        "indexed_chunks": indexed_chunks,
        "skipped_sources": skipped_sources,
        "failed_sources": failed_sources,
        "failures": failures,
    }
