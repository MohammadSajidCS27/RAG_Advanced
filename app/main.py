from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.config import settings
from app.core.pipeline import SyncPipeline
from app.ingestion.registry import build_ingestors
from app.models.schemas import (
    ApiIngestRequest,
    DatabaseIngestRequest,
    InputType,
    OutputType,
    ProcessRequest,
    ReasoningMode,
    TextIngestRequest,
)
from app.source_store import maybe_auto_reindex_saved_sources, register_upload_bytes


app = FastAPI(title=settings.app_name, version=settings.app_version)
ingestors = build_ingestors()
pipeline = SyncPipeline()

UPLOAD_DIR = Path("data/uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _enforce_size(upload: UploadFile) -> None:
    if upload.size is not None and upload.size > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File too large. Max {settings.max_file_size_mb} MB")


def _save_upload(upload: UploadFile) -> str:
    source_type_map = {
        ".pdf": InputType.pdf.value,
        ".png": InputType.image.value,
        ".jpg": InputType.image.value,
        ".jpeg": InputType.image.value,
        ".webp": InputType.image.value,
        ".gif": InputType.image.value,
        ".bmp": InputType.image.value,
        ".wav": InputType.audio.value,
        ".mp3": InputType.audio.value,
        ".m4a": InputType.audio.value,
        ".flac": InputType.audio.value,
        ".mp4": InputType.video.value,
        ".mov": InputType.video.value,
        ".avi": InputType.video.value,
        ".mkv": InputType.video.value,
    }
    file_name = upload.filename or "upload.bin"
    suffix = Path(file_name).suffix.lower()
    source_type = source_type_map.get(suffix)
    if source_type is None:
        raise HTTPException(status_code=400, detail=f"Unsupported upload type: {suffix or 'unknown'}")

    content = upload.file.read()
    entry = register_upload_bytes(
        content=content,
        original_name=file_name,
        source_type=source_type,
        source_id=Path(file_name).stem,
    )
    return entry["stored_path"]


@app.on_event("startup")
def startup_reindex() -> None:
    maybe_auto_reindex_saved_sources(pipeline)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mode": "synchronous", "qdrant_url": settings.qdrant_url}


@app.post("/ingest/text")
def ingest_text(request: TextIngestRequest):
    payload = ingestors[InputType.text].ingest(text=request.text, source_id=request.source_id, metadata=request.metadata)
    result = pipeline.index_payload(payload)
    return {"status": "indexed", "source_type": "text", **result}


@app.post("/ingest/pdf")
def ingest_pdf(file: UploadFile = File(...), source_id: str = Form("pdf-upload")):
    _enforce_size(file)
    path = _save_upload(file)
    payload = ingestors[InputType.pdf].ingest(file_path=path, source_id=source_id, metadata={"original_name": file.filename})
    result = pipeline.index_payload(payload)
    return {"status": "indexed", "source_type": "pdf", **result}


@app.post("/ingest/image")
def ingest_image(file: UploadFile = File(...), source_id: str = Form("image-upload")):
    _enforce_size(file)
    path = _save_upload(file)
    payload = ingestors[InputType.image].ingest(file_path=path, source_id=source_id, metadata={"original_name": file.filename})
    result = pipeline.index_payload(payload)
    return {"status": "indexed", "source_type": "image", **result}


@app.post("/ingest/audio")
def ingest_audio(file: UploadFile = File(...), source_id: str = Form("audio-upload")):
    _enforce_size(file)
    path = _save_upload(file)
    payload = ingestors[InputType.audio].ingest(file_path=path, source_id=source_id, metadata={"original_name": file.filename})
    result = pipeline.index_payload(payload)
    return {"status": "indexed", "source_type": "audio", **result}


@app.post("/ingest/video")
def ingest_video(file: UploadFile = File(...), source_id: str = Form("video-upload")):
    _enforce_size(file)
    path = _save_upload(file)
    try:
        payload = ingestors[InputType.video].ingest(file_path=path, source_id=source_id, metadata={"original_name": file.filename})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Video ingestion failed: {exc}") from exc
    result = pipeline.index_payload(payload)
    return {"status": "indexed", "source_type": "video", **result}


@app.post("/ingest/database")
def ingest_database(request: DatabaseIngestRequest):
    payload = ingestors[InputType.database].ingest(
        source_kind=request.source_kind,
        connection_uri=request.connection_uri,
        query=request.query,
        source_id=request.source_name,
        metadata=request.metadata,
    )
    result = pipeline.index_payload(payload)
    return {"status": "indexed", "source_type": "database", **result}


@app.post("/ingest/api")
def ingest_api(request: ApiIngestRequest):
    payload = ingestors[InputType.api].ingest(
        url=request.url,
        method=request.method,
        headers=request.headers,
        payload=request.payload,
        source_id=request.source_name,
        metadata=request.metadata,
    )
    result = pipeline.index_payload(payload)
    return {"status": "indexed", "source_type": "api", **result}


@app.post("/process")
def process(request: ProcessRequest):
    try:
        metadata = dict(request.metadata or {})
        metadata.setdefault("reasoning_mode", request.reasoning_mode.value)
        response = pipeline.run(
            query=request.query,
            output_type=request.output_type,
            top_k=request.top_k,
            request_metadata=metadata,
        )
        return response.model_dump()
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc


@app.post("/process/any")
def process_any(
    input_type: InputType = Form(...),
    output_type: OutputType = Form(...),
    query: str = Form(...),
    top_k: int = Form(5),
    reasoning_mode: ReasoningMode = Form(ReasoningMode.auto),
    text_input: Optional[str] = Form(None),
    source_id: str = Form("adhoc-source"),
    db_connection_uri: Optional[str] = Form(None),
    db_query: Optional[str] = Form(None),
    db_kind: Optional[str] = Form(None),
    api_url: Optional[str] = Form(None),
    api_method: str = Form("GET"),
    file: Optional[UploadFile] = File(None),
):
    try:
        if input_type == InputType.text:
            if not text_input:
                raise HTTPException(status_code=400, detail="text_input is required for input_type=text")
            payload = ingestors[input_type].ingest(text=text_input, source_id=source_id)

        elif input_type in {InputType.pdf, InputType.image, InputType.audio, InputType.video}:
            if not file:
                raise HTTPException(status_code=400, detail="file is required for file-based inputs")
            _enforce_size(file)
            path = _save_upload(file)
            payload = ingestors[input_type].ingest(file_path=path, source_id=source_id, metadata={"original_name": file.filename})

        elif input_type == InputType.database:
            if not db_connection_uri or not db_query or not db_kind:
                raise HTTPException(status_code=400, detail="db_connection_uri, db_query, db_kind are required")
            payload = ingestors[input_type].ingest(
                source_kind=db_kind,
                connection_uri=db_connection_uri,
                query=db_query,
                source_id=source_id,
            )

        elif input_type == InputType.api:
            if not api_url:
                raise HTTPException(status_code=400, detail="api_url is required for input_type=api")
            payload = ingestors[input_type].ingest(
                url=api_url,
                method=api_method,
                headers={},
                payload={},
                source_id=source_id,
            )
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported input_type: {input_type}")

        pipeline.index_payload(payload)
        suffix_map = {
            OutputType.pdf: ".pdf",
            OutputType.audio: ".mp3",
            OutputType.image: ".png",
            OutputType.video: ".mp4",
        }
        suffix = suffix_map.get(output_type, ".txt")

        response = pipeline.run(
            query=query,
            output_type=output_type,
            top_k=top_k,
            request_metadata={
                "output_path": str(OUTPUT_DIR / f"{source_id}_{output_type.value}{suffix}"),
                "reasoning_mode": reasoning_mode.value,
            },
        )
        return response.model_dump()

    except HTTPException:
        raise
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)})
