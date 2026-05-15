# RAG_Advanced (Sync-First Any-Input -> Any-Output)

This project is a synchronous, modular multimodal RAG backend that supports:
- Inputs: text, PDF, image, audio, video, database (SQL/NoSQL), external API
- Outputs: text, JSON, PDF, image, audio, optional video placeholder

It follows one canonical pipeline:
`ingest -> normalize -> retrieve -> reason -> generate -> deliver`

## Why this architecture

- Ingestion layer exists to isolate source-specific parsing (OCR/STT/PDF/database/API).
- Retrieval layer exists to keep vector indexing/search independent from ingestion and generation.
- Reasoning layer exists to centralize model prompts, guardrails, and LLM provider details.
- Output generation layer exists to render the same reasoning result into different modalities.

This keeps core logic stable when async orchestration is added later.

## 1) High-level architecture diagram (sync-first)

```mermaid
flowchart LR
    C[Client] --> A[FastAPI Sync Endpoint]
    A --> I[Ingestion Layer]
    I --> N[Normalization Layer]
    N --> R[Retrieval Layer - Qdrant]
    R --> L[Reasoning Layer - LLM]
    L --> G[Output Generation Layer]
    G --> D[Delivery in same response]
```

## 2) Unified data flow diagram (Any input -> normalized -> output)

```mermaid
flowchart TD
    IN[Input: text/pdf/image/audio/video/db/api] --> ING[Ingestor adapter]
    ING --> NP[NormalizedPayload chunks]
    NP --> EMB[Embedding Adapter]
    EMB --> Q[(Qdrant vectors + metadata only)]
    Q --> RET[Retriever top-k]
    RET --> RS[Reasoner]
    RS --> RR[ReasoningResult]
    RR --> OG{Output Generator}
    OG --> OT[Text]
    OG --> OJ[JSON]
    OG --> OP[PDF report]
    OG --> OI[Image visual]
    OG --> OA[Audio TTS]
    OG --> OV[Video optional]
```

## 3) Minimal text-only RAG (fully working)

1. Start Qdrant:
```powershell
cd RAG_Advanced
docker compose up -d
```

2. Run API:
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload
```

3. Index text:
```bash
curl -X POST http://127.0.0.1:8010/ingest/text \
  -H "Content-Type: application/json" \
  -d '{
    "text":"RAG stands for retrieval augmented generation.",
    "source_id":"intro"
  }'
```

4. Query text output:
```bash
curl -X POST http://127.0.0.1:8010/process \
  -H "Content-Type: application/json" \
  -d '{
    "input_type":"text",
    "output_type":"text",
    "query":"What is RAG?",
    "top_k":3
  }'
```

## 4) PDF ingestion and indexing

Use `/ingest/pdf` with multipart form file.

## 5) Unified retrieval interface

`app/core/interfaces.py` defines `Retriever` with:
- `index(payload)`
- `retrieve(query, top_k)`

Current implementation: `QdrantRetriever` in `app/retrieval/qdrant_retriever.py`.

## 6) Image OCR ingestion

`ImageOcrIngestor` uses Tesseract OCR and stores extracted text as chunks.

## 7) Audio and video ingestion (transcription)

- `AudioIngestor`: OpenAI-compatible STT.
- `VideoIngestor`: synchronous ffmpeg audio extraction -> `AudioIngestor`.

## 8) Output generators

- Text: `TextGenerator`
- JSON: `JsonGenerator`
- PDF: `PdfGenerator`
- Image: `ImageGenerator`
- Audio: `AudioGenerator`
- Video: `VideoGenerator` (optional placeholder)

## 9) API endpoints and examples

See `docs/API_EXAMPLES.md`.

## 10) Explicit TODO markers for async later

Search for `TODO(async)` in code.

## Common architecture mistakes this project avoids

- Mixing ingestion with retrieval logic.
- Hard-coding a single modality.
- Storing raw binary blobs in vector DB.
- Binding API handlers directly to LLM provider internals.

## Folder structure

```text
RAG_Advanced/
  app/
    core/
    ingestion/
    retrieval/
    reasoning/
    generation/
    models/
    main.py
  docs/
  outputs/
  data/uploads/
```
