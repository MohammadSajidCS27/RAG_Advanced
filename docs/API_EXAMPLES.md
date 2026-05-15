# API Examples (Synchronous)

## Health
`GET /health`

## Ingestion endpoints

- `POST /ingest/text`
- `POST /ingest/pdf` (multipart)
- `POST /ingest/image` (multipart)
- `POST /ingest/audio` (multipart)
- `POST /ingest/video` (multipart)
- `POST /ingest/database`
- `POST /ingest/api`

### Example: Database ingestion (SQL)

```json
{
  "source_name": "sales_db",
  "connection_uri": "sqlite:///./sales.db",
  "query": "SELECT date, revenue, region FROM revenue LIMIT 500;",
  "source_kind": "sql",
  "metadata": {"domain": "finance"}
}
```

### Example: Database ingestion (NoSQL)

```json
{
  "source_name": "mongo_knowledge",
  "connection_uri": "mongodb://localhost:27017",
  "query": "{\"database\":\"school\",\"collection\":\"notes\",\"filter\":{},\"limit\":100}",
  "source_kind": "nosql"
}
```

## Processing endpoints

- `POST /process` for query-only processing from already indexed data.
- `POST /process/any` for one-call ingest + retrieve + reason + generate.

### Example: Text answer

```json
{
  "input_type": "text",
  "output_type": "text",
  "query": "Summarize chapter 1 in 5 points",
  "top_k": 5,
  "metadata": {}
}
```

### Example: JSON answer

```json
{
  "input_type": "pdf",
  "output_type": "json",
  "query": "Extract all deadlines and return structured fields",
  "top_k": 8,
  "metadata": {}
}
```

### Example: Generate PDF report

```json
{
  "input_type": "database",
  "output_type": "pdf",
  "query": "Generate monthly revenue trend report",
  "top_k": 10,
  "metadata": {
    "output_path": "outputs/monthly_report.pdf"
  }
}
```

### Example: Audio output (TTS)

```json
{
  "input_type": "audio",
  "output_type": "audio",
  "query": "Answer based on the lecture transcript",
  "top_k": 6,
  "metadata": {
    "output_path": "outputs/answer.mp3"
  }
}
```
