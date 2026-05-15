from app.ingestion.api_ingestor import ApiIngestor
from app.ingestion.audio_ingestor import AudioIngestor
from app.ingestion.db_ingestor import DatabaseIngestor
from app.ingestion.image_ingestor import ImageOcrIngestor
from app.ingestion.pdf_ingestor import PdfIngestor
from app.ingestion.text_ingestor import TextIngestor
from app.ingestion.video_ingestor import VideoIngestor
from app.models.schemas import InputType


def build_ingestors() -> dict[InputType, object]:
    """Registry avoids modality conditionals spread across the codebase."""
    return {
        InputType.text: TextIngestor(),
        InputType.pdf: PdfIngestor(),
        InputType.image: ImageOcrIngestor(),
        InputType.audio: AudioIngestor(),
        InputType.video: VideoIngestor(),
        InputType.database: DatabaseIngestor(),
        InputType.api: ApiIngestor(),
    }
