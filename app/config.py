import os
from dataclasses import dataclass
from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Centralized config keeps adapters swappable and async-ready later."""

    app_name: str = "RAG Advanced Sync"
    app_version: str = "1.0.0"

    openai_api_key: str = os.getenv("OPENAI_API_KEY") or os.getenv("SIEMENS_API_KEY", "")
    openai_base_url: str = os.getenv("OPENAI_BASE_URL") or os.getenv("SIEMENS_BASE_URL", "")
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-oss-120b")
    embedding_model: str = os.getenv("EMBEDDING_MODEL") or os.getenv("SIEMENS_EMBEDDING_MODEL", "qwen3-embedding-8b")

    # Optional dedicated vision endpoint (e.g., Gemini/OpenAI/Groq).
    # If unset, vision calls fall back to the main chat endpoint.
    vision_api_key: str = os.getenv("VISION_API_KEY", "")
    vision_base_url: str = os.getenv("VISION_BASE_URL", "")
    vision_model: str = os.getenv("VISION_MODEL", "")

    stt_model: str = os.getenv("STT_MODEL", "whisper-large-v3-turbo")
    tts_model: str = os.getenv("TTS_MODEL", "gpt-4o-mini-tts")
    tts_voice: str = os.getenv("TTS_VOICE", "alloy")

    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "multimodal_rag_sync")

    max_file_size_mb: int = int(os.getenv("MAX_FILE_SIZE_MB", "30"))
    request_timeout_seconds: int = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "120"))
    max_chunks_per_request: int = int(os.getenv("MAX_CHUNKS_PER_REQUEST", "200"))


settings = Settings()
