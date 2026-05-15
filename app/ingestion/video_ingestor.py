import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from app.ingestion.audio_ingestor import AudioIngestor
from app.core.interfaces import Ingestor
from app.core.types import NormalizedPayload


class VideoIngestor(Ingestor):
    """Video path extracts audio and reuses AudioIngestor for one transcription flow."""

    def __init__(self) -> None:
        self.audio_ingestor = AudioIngestor()

    def ingest(self, *, file_path: str, source_id: str, metadata: dict | None = None, **kwargs) -> NormalizedPayload:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio:
            temp_audio_path = temp_audio.name

        try:
            if shutil.which("ffmpeg") is None:
                raise RuntimeError(
                    "ffmpeg is required for video ingestion but was not found on PATH. "
                    "Install ffmpeg and restart the terminal."
                )

            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                file_path,
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                temp_audio_path,
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            payload = self.audio_ingestor.ingest(
                file_path=temp_audio_path,
                source_id=source_id,
                metadata={"video_file": Path(file_path).name, **(metadata or {})},
            )
            payload.source_type = "video"
            return payload
        finally:
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
